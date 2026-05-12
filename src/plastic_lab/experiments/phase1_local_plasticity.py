from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
import time
from typing import Any

from plastic_lab.candidate_selection import (
    CandidateEvaluation,
    CandidateSelector,
    candidate_evaluation_to_json,
)
from plastic_lab.checkpoints import (
    CheckpointLedger,
    CheckpointRecord,
    ensure_initial_checkpoint,
    latest_accepted_checkpoint,
    load_adapter_checkpoint,
    load_ledger,
    record_candidate_checkpoint,
    save_adapter_checkpoint,
    update_checkpoint_status,
)
from plastic_lab.config import Phase1Config, load_phase1_config, parse_cli_overrides
from plastic_lab.evals import aggregate_scores, eval_results_to_json, evaluate_old_vs_new
from plastic_lab.model_interface import FakeModel
from plastic_lab.phase2.advisor import advisory_actual_fields, build_phase2_advisor
from plastic_lab.phase2.features import (
    add_candidate_set_features,
    grouped_task_context_features,
    interaction_features,
    task_context_features,
)
from plastic_lab.rollback import reject_and_rollback
from plastic_lab.tasks import Task, load_tasks, tasks_by_split
from plastic_lab.training.fake_trainer import FakeTrainer
from plastic_lab.training.peft_trainer import PEFTLoRATrainer
from plastic_lab.update_candidates import (
    CandidateResult,
    build_candidate_generators,
    candidate_to_json,
    decide_candidate,
)


PHASE2_CANDIDATE_OUTCOMES_PATH = Path("data/outcomes/phase1_candidate_outcomes.jsonl")

LORA_RECIPE_BASE_TYPES = {
    "naive_lora": "naive_lora",
    "naive_lora_low_lr": "naive_lora",
    "naive_lora_medium_lr": "naive_lora",
    "naive_lora_high_lr": "naive_lora",
    "replay_lora": "replay_lora",
    "replay_lora_low_replay": "replay_lora",
    "replay_lora_medium_replay": "replay_lora",
    "replay_lora_high_replay": "replay_lora",
    "replay_lora_low_lr": "replay_lora",
    "replay_lora_high_lr": "replay_lora",
    "rank2_lora": "replay_lora",
    "rank4_lora": "replay_lora",
    "synthetic_replay_lora_stub": "replay_lora",
}


def run_phase1(config: Phase1Config) -> dict[str, Any]:
    run_started_at = time.perf_counter()
    config = _apply_fast_dev_run(config)
    _warn_if_cpu_multi_candidate(config)
    config.results_dir.mkdir(parents=True, exist_ok=True)
    run_checkpoint_dir = config.run_checkpoint_dir
    run_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model = FakeModel(base_offset=0)
    ledger = ensure_initial_checkpoint(run_checkpoint_dir, config.initial_checkpoint_id)
    start_record = _choose_start_checkpoint(ledger, config)
    old_adapter = load_adapter_checkpoint(start_record.adapter_path)

    tasks = load_tasks(config.task_data_path)
    grouped = tasks_by_split(tasks)
    ledger = load_ledger(run_checkpoint_dir / "ledger.json", run_checkpoint_dir / "ACTIVE.json")
    eval_tasks = _eval_tasks_for_config(grouped, config.adapter_config)
    selector = CandidateSelector(
        min_target_delta=config.min_target_delta,
        max_regression_drop=config.max_regression_drop,
        min_holdout_score=config.min_holdout_score,
        target_weight=config.target_weight,
        holdout_weight=config.holdout_weight,
        regression_weight=config.regression_weight,
        evaluator=str(config.adapter_config.get("evaluator", "normalized_exact")),
    )
    phase2_advisor = build_phase2_advisor(config.phase2_advisor, PHASE2_CANDIDATE_OUTCOMES_PATH)
    raw_candidates = _generate_candidates(config, start_record.checkpoint_id, run_checkpoint_dir, grouped, model)
    candidates = _ensure_unique_candidate_ids(raw_candidates, ledger)
    for candidate in candidates:
        _annotate_phase2_prediction(candidate, config, grouped, phase2_advisor)
    if (phase2_advisor is not None and getattr(phase2_advisor, "enabled", False)) or _phase3a_enabled(config):
        _annotate_phase3a_advisor_ranking(candidates)

    evaluations: list[CandidateEvaluation] = []
    for candidate in candidates:
        candidate_adapter = old_adapter.apply_config(candidate.adapter_config)
        candidate_adapter_path = _materialize_candidate_adapter(candidate, candidate_adapter, run_checkpoint_dir)
        ledger = record_candidate_checkpoint(
            ledger=ledger,
            checkpoint_id=candidate.id,
            adapter_path=candidate_adapter_path,
            parent_id=start_record.checkpoint_id,
            status="pending",
            eval_result_path=None,
            make_active=False,
        )
        eval_started_at = time.perf_counter()
        evaluations.append(
            selector.evaluate_candidate(
                model=model,
                old_adapter=old_adapter,
                candidate=candidate,
                adapter_path=candidate_adapter_path,
                eval_tasks=eval_tasks,
            )
        )
        eval_time_seconds = time.perf_counter() - eval_started_at
        latest = evaluations[-1]
        latest.candidate.metadata["eval_time_seconds"] = eval_time_seconds

    selected = selector.select(evaluations)
    selection_details = _selection_details(evaluations, selected)
    for evaluation in evaluations:
        _annotate_phase2_actuals(
            evaluation,
            selected_id=selected.candidate.id if selected is not None else None,
        )
    winner = selected or _best_rejected(evaluations)
    if winner is None:
        raise ValueError("No candidates were generated")

    result_path = config.results_dir / "phase1" / f"{config.run_id}.json"
    result = _build_result_payload(
        config=config,
        start_record=start_record,
        selected=winner,
        all_evaluations=evaluations,
        selection_details=selection_details,
    )
    write_json_result(result, result_path)

    if selected is not None:
        for evaluation in evaluations:
            if evaluation.candidate.id == selected.candidate.id:
                continue
            ledger = update_checkpoint_status(
                ledger=ledger,
                checkpoint_id=evaluation.candidate.id,
                status="rejected",
                eval_result_path=result_path,
                make_active=False,
            )
        ledger = update_checkpoint_status(
            ledger=ledger,
            checkpoint_id=selected.candidate.id,
            status="accepted",
            eval_result_path=result_path,
            make_active=True,
        )
        rollback_performed = False
    else:
        for evaluation in evaluations:
            ledger = reject_and_rollback(
                ledger=ledger,
                rejected_checkpoint_id=evaluation.candidate.id,
                previous_checkpoint_id=start_record.checkpoint_id,
                eval_result_path=str(result_path),
            )
        rollback_performed = True

    final_active = _active_record_for_result(ledger, start_record)
    result["decision"] = "accept" if selected is not None else "reject"
    result["checkpoint_path"] = final_active.adapter_path
    result["active_checkpoint_id"] = final_active.checkpoint_id
    result["rollback_path"] = start_record.adapter_path
    result["rollback_performed"] = rollback_performed
    result["ledger_path"] = str(ledger.path)
    result["candidate_summaries"] = _candidate_summaries(
        evaluations,
        final_active.checkpoint_id,
        selection_details,
    )
    result["total_runtime_seconds"] = time.perf_counter() - run_started_at
    result["timing_summary"] = _timing_summary(result)
    result["experience_outcome_schema_version"] = 1
    result["experience_outcome_log_path"] = str(_experience_outcome_log_path(config))
    result["phase2_candidate_outcome_log_path"] = str(PHASE2_CANDIDATE_OUTCOMES_PATH)
    result["phase3a_advisor_ranking"] = _phase3a_advisor_ranking(result)
    _annotate_phase3b_missed_winner_diagnostics(result)
    write_experience_outcome_log(result, result["experience_outcome_log_path"])
    append_phase2_candidate_outcomes(result)
    write_json_result(result, result_path)
    return result


def _annotate_phase3b_missed_winner_diagnostics(result: dict[str, Any]) -> None:
    if str(result.get("benchmark_name", "")) != "phase3b_harder_symbolic":
        return
    evaluations = [row for row in result.get("candidate_evaluations", []) if isinstance(row, dict)]
    if not evaluations:
        return
    rows = []
    for evaluation in evaluations:
        candidate = evaluation.get("candidate", {})
        metadata = candidate.get("metadata", {}) if isinstance(candidate, dict) else {}
        if not isinstance(metadata, dict):
            metadata = {}
        rows.append((evaluation, metadata))
    selected = next((item for item in rows if bool(item[0].get("selection", {}).get("selected", False))), None)
    top = min(rows, key=lambda item: item[1].get("advisor_rank", 999999), default=None)
    if selected is None or top is None or selected[0] is top[0]:
        return
    top_labels = _phase3b_diagnostic_labels(top[0], selected[0])
    selected_labels = _phase3b_diagnostic_labels(top[0], selected[0], selected_side=True)
    top[1]["phase3b_missed_winner_role"] = "advisor_top"
    top[1]["phase3b_missed_winner_compared_to"] = selected[0].get("candidate", {}).get("id")
    top[1]["phase3b_diagnostic_labels"] = top_labels
    selected[1]["phase3b_missed_winner_role"] = "selected_winner"
    selected[1]["phase3b_missed_winner_compared_to"] = top[0].get("candidate", {}).get("id")
    selected[1]["phase3b_diagnostic_labels"] = selected_labels


def _phase3b_diagnostic_labels(
    top_evaluation: dict[str, Any],
    selected_evaluation: dict[str, Any],
    selected_side: bool = False,
) -> list[str]:
    top = _phase3b_compare_row(top_evaluation)
    selected = _phase3b_compare_row(selected_evaluation)
    labels: list[str] = []
    if top["candidate_recipe"].startswith("replay_lora") and top["replay_examples_used"] < selected["replay_examples_used"]:
        labels.append("overtrusted_replay")
    if selected["lora_rank"] > top["lora_rank"]:
        labels.append("undervalued_capacity")
    if top["predicted_will_regress"] is False and (top["regression_delta"] < 0 or not top["eligible"]):
        labels.append("missed_regression_risk")
    if top["learning_rate"] > selected["learning_rate"] and top["advisor_rank"] < selected["advisor_rank"]:
        labels.append("overvalued_learning_rate")
    if selected["holdout_delta"] > top["holdout_delta"]:
        labels.append("underweighted_holdout_delta")
    if selected["regression_delta"] > top["regression_delta"]:
        labels.append("underweighted_regression_delta")
    if selected_side:
        return [label for label in labels if label in {"undervalued_capacity", "underweighted_holdout_delta", "underweighted_regression_delta"}]
    return labels


def _phase3b_compare_row(evaluation: dict[str, Any]) -> dict[str, Any]:
    candidate = evaluation.get("candidate", {})
    metadata = candidate.get("metadata", {}) if isinstance(candidate, dict) else {}
    candidate_result = evaluation.get("candidate_result", {})
    selection = evaluation.get("selection", {})
    if not isinstance(metadata, dict):
        metadata = {}
    if not isinstance(candidate_result, dict):
        candidate_result = {}
    if not isinstance(selection, dict):
        selection = {}
    return {
        "candidate_recipe": str(metadata.get("candidate_recipe", "")),
        "lora_rank": _optional_int(metadata.get("lora_rank", metadata.get("rank"))) or 0,
        "replay_examples_used": _optional_int(metadata.get("replay_examples_used")) or 0,
        "learning_rate": _optional_float(metadata.get("learning_rate")) or 0.0,
        "target_delta": _optional_float(candidate_result.get("target_delta")) or 0.0,
        "holdout_delta": _optional_float(candidate_result.get("holdout_delta")) or 0.0,
        "regression_delta": _optional_float(candidate_result.get("regression_delta")) or 0.0,
        "eligible": bool(selection.get("eligible", candidate_result.get("accepted", False))),
        "advisor_rank": _optional_float(metadata.get("advisor_rank")) or 999999.0,
        "predicted_will_regress": bool(metadata.get("predicted_will_regress", False)),
    }


def _apply_fast_dev_run(config: Phase1Config) -> Phase1Config:
    if not config.fast_dev_run:
        return config
    adapter_config = dict(config.adapter_config)
    candidate_cap = int(adapter_config.get("fast_dev_candidate_count", 3))
    for key, value in {
        "max_steps": 2,
        "max_new_tokens": 32,
        "max_eval_examples_per_split": 2,
        "max_train_examples": 2,
        "max_replay_examples": 2,
    }.items():
        current = adapter_config.get(key)
        adapter_config[key] = min(int(current), value) if current is not None else value
    adapter_config["fast_dev_run"] = True
    return replace(
        config,
        adapter_config=adapter_config,
        candidate_generators=list(config.candidate_generators[:candidate_cap]),
    )


def _choose_start_checkpoint(ledger: CheckpointLedger, config: Phase1Config) -> CheckpointRecord:
    if config.reset_run or config.active_policy == "fresh_base":
        base = next(
            (record for record in ledger.records if record.checkpoint_id == config.initial_checkpoint_id),
            None,
        )
        if base is None:
            raise ValueError(f"Base checkpoint missing: {config.initial_checkpoint_id}")
        return base
    return latest_accepted_checkpoint(ledger)


def _run_mode(config: Phase1Config) -> str:
    if config.reset_run or config.active_policy == "fresh_base":
        return "fresh"
    return "continual"


def _active_record_for_result(ledger: CheckpointLedger, fallback: CheckpointRecord) -> CheckpointRecord:
    if ledger.active_checkpoint_id is None:
        return fallback
    return next(
        (record for record in ledger.records if record.checkpoint_id == ledger.active_checkpoint_id),
        fallback,
    )


def write_json_result(result: dict[str, Any], path: str | Path) -> Path:
    result_path = Path(path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result_path


def write_experience_outcome_log(result: dict[str, Any], path: str | Path) -> Path:
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(_experience_outcome_rows(result))
    log_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return log_path


def append_phase2_candidate_outcomes(
    result: dict[str, Any],
    path: str | Path = PHASE2_CANDIDATE_OUTCOMES_PATH,
) -> Path:
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rows = phase2_candidate_outcome_rows(result)
    with log_path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return log_path


def phase2_candidate_outcome_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    summary_by_candidate = {
        str(summary.get("candidate_name")): summary
        for summary in result.get("candidate_summaries", [])
        if isinstance(summary, dict)
    }
    rows: list[dict[str, Any]] = []
    for evaluation in result.get("candidate_evaluations", []):
        if not isinstance(evaluation, dict):
            continue
        candidate = evaluation.get("candidate", {})
        candidate_result = evaluation.get("candidate_result", {})
        selection = evaluation.get("selection", {})
        if not isinstance(candidate, dict) or not isinstance(candidate_result, dict):
            continue
        candidate_id = str(candidate.get("id", candidate_result.get("candidate_id", "unknown")))
        summary = summary_by_candidate.get(candidate_id, {})
        metadata = candidate.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        adapter_config = candidate.get("adapter_config", {})
        if not isinstance(adapter_config, dict):
            adapter_config = {}
        training_selection = str(
            summary.get("training_selection")
            or metadata.get("training_selection")
            or adapter_config.get("training_selection")
            or _training_selection_from_candidate_json(candidate)
        )
        candidate_recipe = _candidate_recipe(candidate_id, metadata, adapter_config, training_selection)
        learning_rate = _optional_float(
            metadata.get("learning_rate", adapter_config.get("learning_rate"))
        )
        replay_examples = summary.get("replay_examples_used")
        rank = _optional_int(metadata.get("rank", adapter_config.get("rank")))
        training_examples = candidate.get("training_examples", [])
        if not isinstance(training_examples, list):
            training_examples = []
        base_row = {
                "run_id": result.get("run_id"),
                "seed": result.get("seed"),
                "candidate_id": candidate_id,
                "canonical_candidate_type": _canonical_candidate_type(candidate_id, metadata, training_selection),
                "candidate_recipe": candidate_recipe,
                "recipe_family": metadata.get("recipe_family", adapter_config.get("recipe_family", candidate_recipe)),
                "training_selection": training_selection,
                "task_families": _task_families(evaluation),
                "train_examples_used": summary.get("train_examples_used"),
                "replay_examples_used": summary.get("replay_examples_used"),
                "optimizer_steps": summary.get("optimizer_steps"),
                "learning_rate": learning_rate,
                "learning_rate_bucket": _learning_rate_bucket(learning_rate),
                "replay_count_bucket": _replay_count_bucket(_optional_int(replay_examples)),
                "lora_rank": rank,
                "lora_rank_bucket": _lora_rank_bucket(rank),
                "lora_alpha": metadata.get("lora_alpha", adapter_config.get("lora_alpha", adapter_config.get("alpha"))),
                "replay_ratio": metadata.get("replay_ratio", adapter_config.get("replay_ratio")),
                "synthetic_replay_enabled": bool(metadata.get("synthetic_replay_enabled", adapter_config.get("synthetic_replay_enabled", False))),
                "target_delta": candidate_result.get("target_delta"),
                "holdout_delta": candidate_result.get("holdout_delta"),
                "regression_delta": candidate_result.get("regression_delta"),
                "eligible": selection.get("eligible", candidate_result.get("accepted")),
                "selected": selection.get("selected", False),
                "decision": _experience_decision(candidate_result, selection),
                "reject_reason": candidate_result.get("reject_reason", ""),
                "broken_regression_task_ids": _broken_regression_task_ids(evaluation),
                "checkpoint_path": evaluation.get("candidate_checkpoint_path"),
                "adapter_size": summary.get("adapter_size", metadata.get("adapter_size_bytes")),
                "training_time": summary.get(
                    "train_runtime",
                    metadata.get("training_time_seconds", metadata.get("train_runtime")),
                ),
                "evaluator": result.get("evaluator", adapter_config.get("evaluator", "normalized_exact")),
                "benchmark_name": result.get("benchmark_name", "unknown"),
                "task_family_counts": _task_family_counts(evaluation),
                **_phase2_prediction_fields(metadata),
            }
        base_row.update(
            task_context_features(
                [
                    row for row in evaluation.get("eval_results", [])
                    if isinstance(row, dict)
                ],
                [
                    row for row in training_examples
                    if isinstance(row, dict)
                ],
            )
        )
        base_row.update(interaction_features(base_row))
        rows.append(base_row)
    return add_candidate_set_features(rows)


def _phase2_prediction_fields(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "predicted_will_regress",
        "predicted_will_regress_probability",
        "predicted_will_be_accepted",
        "predicted_will_be_accepted_probability",
        "predicted_will_be_selected",
        "predicted_will_be_selected_probability",
        "predictor_name",
        "predictor_training_snapshot",
        "prediction_timestamp",
        "actual_will_regress",
        "actual_will_be_accepted",
        "actual_will_be_selected",
        "prediction_correct_will_regress",
        "prediction_correct_will_be_accepted",
        "prediction_correct_will_be_selected",
        "calibration_error_will_regress",
        "calibration_error_will_be_accepted",
        "calibration_error_will_be_selected",
        "calibration_error",
        "advisor_risk_score",
        "advisor_selection_score",
        "advisor_rank",
        "advisor_rank_reason",
        "advisor_sorted_candidate_ids",
        "dry_run_pruning",
        "advisor_pruned",
        "phase3b_missed_winner_role",
        "phase3b_missed_winner_compared_to",
        "phase3b_diagnostic_labels",
    ]
    return {key: metadata[key] for key in keys if key in metadata}


def _canonical_candidate_type(candidate_id: str, metadata: dict[str, Any], training_selection: str) -> str:
    candidate_type = str(
        metadata.get("name")
        or metadata.get("generator")
        or metadata.get("candidate_type")
        or training_selection
        or ""
    )
    aliases = {
        "target_only": "naive_lora",
        "target-only": "naive_lora",
        "target_plus_replay": "replay_lora",
        "target_with_replay": "replay_lora",
        "target-with-replay": "replay_lora",
    }
    if candidate_type in aliases:
        return aliases[candidate_type]
    if candidate_type in {"naive_lora", "replay_lora"}:
        return candidate_type
    normalized_id = candidate_id.replace("_", "-")
    if "naive-lora" in normalized_id or "target-only" in normalized_id:
        return "naive_lora"
    if "replay-lora" in normalized_id or "target-with-replay" in normalized_id:
        return "replay_lora"
    return candidate_type or candidate_id


def _candidate_recipe(
    candidate_id: str,
    metadata: dict[str, Any],
    adapter_config: dict[str, Any],
    training_selection: str,
) -> str:
    raw = str(
        metadata.get("candidate_recipe")
        or adapter_config.get("candidate_recipe")
        or metadata.get("generator")
        or adapter_config.get("training_selection")
        or training_selection
        or ""
    )
    return _normalize_candidate_recipe(raw, candidate_id)


def _normalize_candidate_recipe(value: str, candidate_id: str = "") -> str:
    combined = f"{value} {candidate_id}".replace("-", "_").lower()
    for recipe in [
        "naive_lora_high_lr",
        "naive_lora_low_lr",
        "replay_lora_low_replay",
        "replay_lora_high_lr",
        "replay_lora_high_replay",
        "replay_lora_low_lr",
        "rank2_lora",
        "rank4_lora",
        "naive_lora_medium_lr",
        "replay_lora_medium_replay",
        "synthetic_replay_lora_stub",
    ]:
        if recipe in combined:
            return recipe
    aliases = {
        "target_only": "naive_lora",
        "target_plus_replay": "replay_lora",
        "target_with_replay": "replay_lora",
    }
    for legacy, normalized in aliases.items():
        if legacy in combined:
            return normalized
    if "naive_lora" in combined:
        return "naive_lora"
    if "replay_lora" in combined:
        return "replay_lora"
    return value or "unknown"


def _learning_rate_bucket(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value <= 0.0001:
        return "low"
    if value >= 0.0005:
        return "high"
    return "medium"


def _replay_count_bucket(value: int | None) -> str:
    if value is None:
        return "unknown"
    if value <= 0:
        return "none"
    if value <= 4:
        return "low"
    if value <= 8:
        return "medium"
    return "high"


def _lora_rank_bucket(value: int | None) -> str:
    if value is None:
        return "unknown"
    if value <= 2:
        return "rank2"
    if value <= 4:
        return "rank4"
    return "rank_gt4"


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _recipe_from_candidate_id(candidate_id: str) -> str:
    normalized_id = candidate_id.replace("-", "_")
    for recipe in sorted(LORA_RECIPE_BASE_TYPES, key=len, reverse=True):
        if recipe in normalized_id:
            return recipe
    return _normalize_candidate_recipe("", candidate_id) if candidate_id else ""


def _task_families(evaluation: dict[str, Any]) -> list[str]:
    families = {
        str(row.get("family"))
        for row in evaluation.get("eval_results", [])
        if isinstance(row, dict) and row.get("family")
    }
    return sorted(families)


def _task_family_counts(evaluation: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in evaluation.get("eval_results", []):
        if not isinstance(row, dict) or not row.get("family"):
            continue
        family = str(row["family"])
        counts[family] = counts.get(family, 0) + 1
    return dict(sorted(counts.items()))


def _broken_regression_task_ids(evaluation: dict[str, Any]) -> list[str]:
    return [
        str(row.get("task_id"))
        for row in evaluation.get("eval_results", [])
        if isinstance(row, dict)
        and row.get("split") == "regression"
        and bool(row.get("regression_failure", False))
        and row.get("task_id")
    ]


def _training_selection_from_candidate_json(candidate: dict[str, Any]) -> str:
    examples = candidate.get("training_examples", [])
    if isinstance(examples, list) and any(
        isinstance(task, dict) and task.get("split") == "regression"
        for task in examples
    ):
        return "target_plus_replay"
    return "target_only"


def _experience_outcome_log_path(config: Phase1Config) -> Path:
    return config.results_dir / "phase1_experience" / f"{config.run_id}.jsonl"


def _experience_outcome_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    summary_by_candidate = {
        str(summary.get("candidate_name")): summary
        for summary in result.get("candidate_summaries", [])
        if isinstance(summary, dict)
    }
    for evaluation in result.get("candidate_evaluations", []):
        if not isinstance(evaluation, dict):
            continue
        candidate = evaluation.get("candidate", {})
        candidate_result = evaluation.get("candidate_result", {})
        selection = evaluation.get("selection", {})
        candidate_id = str(candidate.get("id", candidate_result.get("candidate_id", "unknown")))
        summary = summary_by_candidate.get(candidate_id, {})
        base_row = _experience_candidate_base(result, evaluation, candidate_id, summary, selection)
        rows.append(
            {
                **base_row,
                "record_type": "candidate_outcome",
                "aggregate": evaluation.get("aggregate", {}),
            }
        )
        for task_result in evaluation.get("eval_results", []):
            if not isinstance(task_result, dict):
                continue
            rows.append(
                {
                    **base_row,
                    "record_type": "task_outcome",
                    "task_id": task_result.get("task_id"),
                    "family": task_result.get("family"),
                    "split": task_result.get("split"),
                    "input": task_result.get("input"),
                    "expected_output": task_result.get("expected_output"),
                    "old_output": task_result.get("old_output"),
                    "new_output": task_result.get("new_output"),
                    "old_score": task_result.get("old_score"),
                    "new_score": task_result.get("new_score"),
                    "delta": task_result.get("delta"),
                    "changed_behavior": task_result.get("changed_behavior"),
                    "regression_failure": task_result.get("regression_failure"),
                    "improvement": task_result.get("improvement"),
                    "passed": task_result.get("passed"),
                    "notes": task_result.get("notes"),
                }
            )
    return rows


def _experience_candidate_base(
    result: dict[str, Any],
    evaluation: dict[str, Any],
    candidate_id: str,
    summary: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    candidate = evaluation.get("candidate", {})
    candidate_result = evaluation.get("candidate_result", {})
    metadata = candidate.get("metadata", {}) if isinstance(candidate, dict) else {}
    if not isinstance(metadata, dict):
        metadata = {}
    return {
        "schema_version": result.get("experience_outcome_schema_version", 1),
        "phase": result.get("phase"),
        "run_id": result.get("run_id"),
        "seed": result.get("seed"),
        "run_mode": result.get("run_mode"),
        "starting_checkpoint_id": result.get("starting_checkpoint_id"),
        "final_active_checkpoint_id": result.get("active_checkpoint_id"),
        "rollback_performed": result.get("rollback_performed"),
        "candidate_id": candidate_id,
        "candidate_type": metadata.get("generator", metadata.get("training_selection")),
        "training_selection": summary.get("training_selection", metadata.get("training_selection")),
        "candidate_checkpoint_path": evaluation.get("candidate_checkpoint_path"),
        "target_delta": candidate_result.get("target_delta"),
        "holdout_delta": candidate_result.get("holdout_delta"),
        "regression_delta": candidate_result.get("regression_delta"),
        "eligible": selection.get("eligible", candidate_result.get("accepted")),
        "selected": selection.get("selected", False),
        "accepted": candidate_result.get("accepted"),
        "decision": _experience_decision(candidate_result, selection),
        "reject_reason": candidate_result.get("reject_reason", ""),
        "weighted_score": selection.get("weighted_score", candidate_result.get("weighted_score")),
        "selection_rank": selection.get("selection_rank"),
        "selection_reason": selection.get("selection_reason", ""),
        "train_examples_used": summary.get("train_examples_used"),
        "replay_examples_used": summary.get("replay_examples_used"),
        "optimizer_steps": summary.get("optimizer_steps"),
        "train_runtime": summary.get("train_runtime"),
        "train_loss": summary.get("train_loss"),
        "trainable_params": summary.get("trainable_params"),
        "adapter_size": summary.get("adapter_size"),
        "timed_out": summary.get("timed_out", candidate_result.get("timed_out", False)),
        **_phase2_prediction_fields(metadata),
    }


def _experience_decision(candidate_result: dict[str, Any], selection: dict[str, Any]) -> str:
    if selection.get("selected", False):
        return "selected"
    if candidate_result.get("accepted", False):
        return "eligible_not_selected"
    return "rejected"


def _annotate_phase2_prediction(
    candidate: Any,
    config: Phase1Config,
    grouped: dict[Any, list[Task]],
    advisor: Any,
) -> None:
    if (advisor is None or not getattr(advisor, "enabled", False)) and not _phase3a_enabled(config):
        return
    row = _phase2_candidate_feature_row(candidate, config, grouped)
    metadata = _candidate_metadata(candidate)
    metadata.update(row)
    if advisor is not None and getattr(advisor, "enabled", False):
        metadata.update(advisor.predict(row))
    else:
        metadata.setdefault("predictor_name", "phase3a_heuristic_advisor")
        metadata.setdefault("predicted_will_regress", _heuristic_regression_risk(metadata) >= 0.5)
        metadata.setdefault("predicted_will_regress_probability", _heuristic_regression_risk(metadata))
        metadata.setdefault("predicted_will_be_accepted", _heuristic_acceptance(metadata) >= 0.5)
        metadata.setdefault("predicted_will_be_accepted_probability", _heuristic_acceptance(metadata))
        metadata.setdefault("predicted_will_be_selected", _heuristic_acceptance(metadata) >= 0.5)
        metadata.setdefault("predicted_will_be_selected_probability", _heuristic_acceptance(metadata))
    _annotate_phase3a_scores(metadata)


def _phase3a_enabled(config: Phase1Config) -> bool:
    return bool(config.adapter_config.get("phase3a_candidate_expansion", False))


def _annotate_phase3a_scores(metadata: dict[str, Any]) -> None:
    risk_probability = metadata.get("predicted_will_regress_probability")
    accepted_probability = metadata.get("predicted_will_be_accepted_probability")
    selected_probability = metadata.get("predicted_will_be_selected_probability")
    risk_score = float(risk_probability if risk_probability is not None else _heuristic_regression_risk(metadata))
    acceptance_score = float(accepted_probability if accepted_probability is not None else _heuristic_acceptance(metadata))
    selection_prior = float(selected_probability if selected_probability is not None else acceptance_score)
    metadata["advisor_risk_score"] = risk_score
    metadata["advisor_selection_score"] = selection_prior + acceptance_score - risk_score
    metadata["advisor_rank_reason"] = "ranked by predicted selection and acceptance minus regression risk"


def _annotate_phase3a_advisor_ranking(candidates: list[Any]) -> None:
    ranked = sorted(
        candidates,
        key=lambda candidate: (
            -float(_candidate_metadata(candidate).get("advisor_selection_score", 0.0)),
            float(_candidate_metadata(candidate).get("advisor_risk_score", 1.0)),
            candidate.id,
        ),
    )
    sorted_ids = [candidate.id for candidate in ranked]
    for rank, candidate in enumerate(ranked, start=1):
        metadata = _candidate_metadata(candidate)
        if "advisor_risk_score" not in metadata or "advisor_selection_score" not in metadata:
            _annotate_phase3a_scores(metadata)
        metadata["advisor_rank"] = rank
        metadata["advisor_sorted_candidate_ids"] = sorted_ids
        metadata["dry_run_pruning"] = bool(metadata.get("dry_run_pruning", False))
        metadata["advisor_pruned"] = False


def _heuristic_regression_risk(row: dict[str, Any]) -> float:
    recipe = str(row.get("candidate_recipe", "")).lower()
    if "naive_lora_high_lr" in recipe:
        return 0.85
    if "replay_lora_high_lr" in recipe:
        return 0.55
    if "low_replay" in recipe:
        return 0.45
    if "naive_lora" in recipe:
        return 0.65
    if "replay_lora" in recipe:
        return 0.20
    return 0.50


def _heuristic_acceptance(row: dict[str, Any]) -> float:
    recipe = str(row.get("candidate_recipe", "")).lower()
    if "high_replay" in recipe:
        return 0.78
    if "replay_lora" in recipe:
        return 0.72
    if "naive_lora_low_lr" in recipe:
        return 0.55
    if "naive_lora" in recipe:
        return 0.35
    return 0.50


def _annotate_phase2_actuals(evaluation: CandidateEvaluation, selected_id: str | None) -> None:
    candidate = evaluation.candidate
    metadata = _candidate_metadata(candidate)
    actual_row = {
        **metadata,
        "candidate_id": candidate.id,
        "regression_delta": evaluation.candidate_result.regression_delta,
        "eligible": evaluation.candidate_result.accepted,
        "selected": candidate.id == selected_id,
        "broken_regression_task_ids": [
            result.task_id for result in evaluation.eval_results if result.regression_failure
        ],
    }
    metadata.update(advisory_actual_fields(actual_row))


def _phase2_candidate_feature_row(
    candidate: Any,
    config: Phase1Config,
    grouped: dict[Any, list[Task]],
) -> dict[str, Any]:
    metadata = _candidate_metadata(candidate)
    adapter_config = getattr(candidate, "adapter_config", {})
    training_examples = list(getattr(candidate, "training_examples", []))
    replay_examples = [task for task in training_examples if getattr(task, "split", "") == "regression"]
    training_selection = str(metadata.get("training_selection") or adapter_config.get("training_selection") or _training_selection(candidate))
    recipe = _candidate_recipe(candidate.id, metadata, adapter_config, training_selection)
    learning_rate = _optional_float(metadata.get("learning_rate", adapter_config.get("learning_rate")))
    rank = _optional_int(metadata.get("rank", adapter_config.get("rank")))
    row = {
        "run_id": config.run_id,
        "seed": config.seed,
        "candidate_id": candidate.id,
        "canonical_candidate_type": str(metadata.get("canonical_candidate_type") or adapter_config.get("canonical_candidate_type") or _canonical_candidate_type(candidate.id, metadata, training_selection)),
        "candidate_recipe": recipe,
        "training_selection": training_selection,
        "task_families": sorted({task.family for split in ("target_eval", "holdout", "regression") for task in grouped[split] if task.family}),
        "task_family_counts": _grouped_task_family_counts(grouped),
        "train_examples_used": sum(1 for task in training_examples if getattr(task, "split", "") == "train"),
        "replay_examples_used": len(replay_examples),
        "optimizer_steps": metadata.get("optimizer_steps"),
        "learning_rate": learning_rate,
        "learning_rate_bucket": _learning_rate_bucket(learning_rate),
        "replay_count_bucket": _replay_count_bucket(len(replay_examples)),
        "lora_rank": rank,
        "lora_rank_bucket": _lora_rank_bucket(rank),
        "training_time": metadata.get("training_time_seconds", metadata.get("train_runtime")),
        "adapter_size": metadata.get("adapter_size_bytes"),
        "benchmark_name": _benchmark_name(config.task_data_path),
        "evaluator": str(config.adapter_config.get("evaluator", "normalized_exact")),
    }
    row.update(grouped_task_context_features(grouped))
    row.update(
        task_context_features(
            [_task_to_feature_row(task) for split in ("target_eval", "holdout", "regression") for task in grouped[split]],
            [_task_to_feature_row(task) for task in training_examples],
        )
    )
    row.update(interaction_features(row))
    return _with_candidate_set_context(row, config, grouped)


def _with_candidate_set_context(
    row: dict[str, Any],
    config: Phase1Config,
    grouped: dict[Any, list[Task]],
) -> dict[str, Any]:
    candidates = _candidate_feature_rows_from_config(config, grouped)
    if not any(item.get("candidate_id") == row.get("candidate_id") for item in candidates):
        candidates.append(dict(row))
    enriched = add_candidate_set_features(candidates)
    for item in enriched:
        if item.get("candidate_id") == row.get("candidate_id"):
            return {**row, **{key: item[key] for key in item if key not in row or key in {
                "candidate_count_in_run",
                "candidate_recipe_rank_by_prior_acceptance",
                "candidate_recipe_rank_by_prior_regression_risk",
                "candidate_recipe_rank_by_replay_count",
                "candidate_recipe_rank_by_learning_rate",
                "is_highest_prior_acceptance_candidate",
                "is_lowest_prior_regression_risk_candidate",
                "competing_candidate_recipes",
            }}}
    return row


def _candidate_feature_rows_from_config(
    config: Phase1Config,
    grouped: dict[Any, list[Task]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for generator_name in config.candidate_generators:
        adapter_config = dict(config.adapter_config)
        candidate_id = f"{config.run_id}-{generator_name}"
        if config.trainer == "peft" and generator_name in LORA_RECIPE_BASE_TYPES:
            adapter_config = _lora_candidate_config(
                config,
                grouped,
                config.run_checkpoint_dir,
                candidate_id,
                generator_name,
            )
        recipe = _normalize_candidate_recipe(
            str(adapter_config.get("candidate_recipe", generator_name)),
            candidate_id,
        )
        learning_rate = _optional_float(adapter_config.get("learning_rate"))
        rank = _optional_int(adapter_config.get("rank"))
        replay_examples = int(adapter_config.get("max_replay_examples") or 0)
        if _lora_base_generator(generator_name) == "naive_lora" if generator_name in LORA_RECIPE_BASE_TYPES else generator_name == "target_only":
            replay_examples = 0
        row = {
            "run_id": config.run_id,
            "candidate_id": candidate_id,
            "candidate_recipe": recipe,
            "canonical_candidate_type": LORA_RECIPE_BASE_TYPES.get(generator_name, _normalize_candidate_recipe(generator_name)),
            "learning_rate": learning_rate,
            "learning_rate_bucket": _learning_rate_bucket(learning_rate),
            "replay_examples_used": replay_examples,
            "replay_count_bucket": _replay_count_bucket(replay_examples),
            "lora_rank": rank,
            "lora_rank_bucket": _lora_rank_bucket(rank),
        }
        row.update(interaction_features(row))
        rows.append(row)
    return rows


def _task_to_feature_row(task: Task) -> dict[str, Any]:
    return {
        "task_id": task.id,
        "family": task.family,
        "split": task.split,
        "input": task.input,
        "expected": task.expected,
        "metadata": task.metadata,
    }


def _grouped_task_family_counts(grouped: dict[Any, list[Task]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in ("target_eval", "holdout", "regression"):
        for task in grouped[split]:
            if not task.family:
                continue
            counts[task.family] = counts.get(task.family, 0) + 1
    return dict(sorted(counts.items()))


def _build_trainer(config: Phase1Config, parent_checkpoint: str, run_checkpoint_dir: Path) -> Any:
    candidate_id = f"{config.run_id}-candidate-1"
    if config.trainer == "fake":
        return FakeTrainer(parent_checkpoint=parent_checkpoint, candidate_id=candidate_id)
    if config.trainer == "peft":
        return PEFTLoRATrainer(
            parent_checkpoint=parent_checkpoint,
            candidate_id=candidate_id,
            output_dir=run_checkpoint_dir / candidate_id,
        )
    raise ValueError(f"Unsupported trainer: {config.trainer}")


def _generate_candidates(
    config: Phase1Config,
    parent_checkpoint: str,
    run_checkpoint_dir: Path,
    grouped: dict[Any, list[Task]],
    model: Any,
) -> list[Any]:
    if config.trainer == "fake":
        fake_candidates = []
        standard_names = [name for name in config.candidate_generators if name not in LORA_RECIPE_BASE_TYPES]
        if standard_names:
            fake_candidates.extend(
                generator.generate(config.run_id, parent_checkpoint, config.adapter_config, grouped)
                for generator in build_candidate_generators(standard_names)
            )
        fake_candidates.extend(
            _fake_lora_recipe_candidate(config, parent_checkpoint, run_checkpoint_dir, grouped, name)
            for name in config.candidate_generators
            if name in LORA_RECIPE_BASE_TYPES
        )
        return fake_candidates
    if config.trainer == "peft":
        return [
            _train_lora_candidate(
                config=config,
                parent_checkpoint=parent_checkpoint,
                run_checkpoint_dir=run_checkpoint_dir,
                grouped=grouped,
                model=model,
                generator_name=name,
            )
            for name in config.candidate_generators
        ]
    return [
        _build_trainer(config, parent_checkpoint, run_checkpoint_dir).train_candidate(
            model,
            config.adapter_config,
            grouped["train"],
        )
    ]


def _fake_lora_recipe_candidate(
    config: Phase1Config,
    parent_checkpoint: str,
    run_checkpoint_dir: Path,
    grouped: dict[Any, list[Task]],
    generator_name: str,
) -> Any:
    from plastic_lab.update_candidates import make_candidate_update

    candidate_id = f"{config.run_id}-{generator_name}"
    adapter_config = _lora_candidate_config(config, grouped, run_checkpoint_dir, candidate_id, generator_name)
    base_generator = _lora_base_generator(generator_name)
    training_examples = _limit_tasks(
        grouped["train"],
        adapter_config.get("max_train_examples", adapter_config.get("max_target_examples")),
    )
    if base_generator == "replay_lora":
        training_examples = training_examples + _limit_tasks(
            grouped["regression"],
            adapter_config.get("max_replay_examples"),
        )
    metadata = _recipe_metadata_from_config(generator_name, adapter_config)
    return make_candidate_update(
        candidate_id=candidate_id,
        parent_checkpoint=parent_checkpoint,
        update_type="fake_adapter",
        adapter_config=adapter_config,
        training_examples=training_examples,
        metadata=metadata,
    )


def _train_lora_candidate(
    config: Phase1Config,
    parent_checkpoint: str,
    run_checkpoint_dir: Path,
    grouped: dict[Any, list[Task]],
    model: Any,
    generator_name: str,
) -> Any:
    if generator_name not in LORA_RECIPE_BASE_TYPES:
        raise ValueError(f"Unsupported LoRA candidate generator: {generator_name}")
    candidate_id = f"{config.run_id}-{generator_name}"
    adapter_config = _lora_candidate_config(config, grouped, run_checkpoint_dir, candidate_id, generator_name)
    base_generator = _lora_base_generator(generator_name)
    trainer = PEFTLoRATrainer(
        parent_checkpoint=parent_checkpoint,
        candidate_id=candidate_id,
        output_dir=run_checkpoint_dir / candidate_id,
    )
    training_examples = _limit_tasks(
        grouped["train"],
        adapter_config.get("max_train_examples", adapter_config.get("max_target_examples")),
    )
    if base_generator == "replay_lora":
        training_examples = training_examples + _limit_tasks(
            grouped["regression"],
            adapter_config.get("max_replay_examples"),
        )
    started_at = time.perf_counter()
    candidate = trainer.train_candidate(model, adapter_config, training_examples)
    elapsed = time.perf_counter() - started_at
    return _mark_timeout_if_needed(_with_recipe_metadata(candidate, generator_name), adapter_config, elapsed)


def _with_recipe_metadata(candidate: Any, generator_name: str) -> Any:
    adapter_config = getattr(candidate, "adapter_config", {})
    metadata = {
        **_candidate_metadata(candidate),
        **_recipe_metadata_from_config(generator_name, adapter_config),
    }
    return replace(candidate, metadata=metadata)


def _recipe_metadata_from_config(generator_name: str, adapter_config: dict[str, Any]) -> dict[str, Any]:
    base = _lora_base_generator(generator_name)
    return {
        "candidate_recipe": generator_name,
        "generator": base,
        "canonical_candidate_type": base,
        "recipe_family": adapter_config.get("recipe_family", generator_name),
        "learning_rate": adapter_config.get("learning_rate"),
        "rank": adapter_config.get("rank"),
        "lora_rank": adapter_config.get("rank"),
        "lora_alpha": adapter_config.get("lora_alpha", adapter_config.get("alpha")),
        "replay_ratio": adapter_config.get("replay_ratio"),
        "synthetic_replay_enabled": bool(adapter_config.get("synthetic_replay_enabled", False)),
        "training_selection": "target_only" if base == "naive_lora" else "target_plus_replay",
        "dry_run_pruning": bool(adapter_config.get("dry_run_pruning", False)),
    }


def _eval_tasks_for_config(grouped: dict[Any, list[Task]], adapter_config: dict[str, Any]) -> list[Task]:
    default_limit = adapter_config.get("max_eval_examples_per_split", adapter_config.get("max_eval_per_split"))
    return (
        _limit_tasks(
            grouped["target_eval"],
            adapter_config.get("max_target_eval_examples", default_limit),
        )
        + _limit_tasks(
            grouped["holdout"],
            adapter_config.get("max_holdout_examples", default_limit),
        )
        + _limit_tasks(
            grouped["regression"],
            adapter_config.get("max_regression_examples", default_limit),
        )
        + _limit_tasks(
            grouped["general"],
            adapter_config.get("max_general_examples", default_limit),
        )
    )


def _limit_tasks(tasks: list[Task], limit: Any) -> list[Task]:
    if limit is None:
        return list(tasks)
    count = int(limit)
    if count < 0:
        raise ValueError(f"Task limit must be non-negative, got {count}")
    return list(tasks[:count])


def _mark_timeout_if_needed(candidate: Any, adapter_config: dict[str, Any], elapsed_seconds: float) -> Any:
    limit = adapter_config.get("time_limit_seconds")
    if limit is None:
        return candidate
    timed_out = elapsed_seconds > float(limit)
    metadata = {
        **_candidate_metadata(candidate),
        "time_limit_seconds": float(limit),
        "timed_out": timed_out,
    }
    if timed_out:
        metadata["timeout_reason"] = "time_limit_seconds_exceeded"
    return replace(candidate, metadata=metadata)


def _warn_if_cpu_multi_candidate(config: Phase1Config) -> None:
    if config.trainer != "peft":
        return
    device = str(config.adapter_config.get("device", "")).lower()
    force_cpu = bool(config.adapter_config.get("force_cpu", False))
    if (device == "cpu" or force_cpu) and len(config.candidate_generators) > 1:
        print(
            "warning: CPU PEFT run with multiple candidates can be slow; "
            "use max_steps, time_limit_seconds, and example caps for demos."
        )


def _candidate_summaries(
    evaluations: list[CandidateEvaluation],
    active_checkpoint_after_decision: str,
    selection_details: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        _candidate_summary(evaluation, active_checkpoint_after_decision, selection_details)
        for evaluation in evaluations
    ]


def _phase3a_advisor_ranking(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    summary_by_candidate = {
        str(summary.get("candidate_name")): summary
        for summary in result.get("candidate_summaries", [])
        if isinstance(summary, dict)
    }
    for evaluation in result.get("candidate_evaluations", []):
        if not isinstance(evaluation, dict):
            continue
        candidate = evaluation.get("candidate", {})
        if not isinstance(candidate, dict):
            continue
        metadata = candidate.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        candidate_id = str(candidate.get("id", "unknown"))
        candidate_result = evaluation.get("candidate_result", {})
        selection = evaluation.get("selection", {})
        summary = summary_by_candidate.get(candidate_id, {})
        rows.append(
            {
                "candidate_id": candidate_id,
                "candidate_recipe": metadata.get("candidate_recipe"),
                "canonical_candidate_type": metadata.get("canonical_candidate_type"),
                "advisor_rank": metadata.get("advisor_rank"),
                "advisor_risk_score": metadata.get("advisor_risk_score"),
                "advisor_selection_score": metadata.get("advisor_selection_score"),
                "predicted_will_regress": metadata.get("predicted_will_regress"),
                "predicted_will_be_accepted": metadata.get("predicted_will_be_accepted"),
                "predicted_will_be_selected": metadata.get("predicted_will_be_selected"),
                "target_delta": candidate_result.get("target_delta") if isinstance(candidate_result, dict) else None,
                "holdout_delta": candidate_result.get("holdout_delta") if isinstance(candidate_result, dict) else None,
                "regression_delta": candidate_result.get("regression_delta") if isinstance(candidate_result, dict) else None,
                "eligible": selection.get("eligible") if isinstance(selection, dict) else None,
                "selected": selection.get("selected") if isinstance(selection, dict) else None,
                "actual_selection_rank": selection.get("selection_rank") if isinstance(selection, dict) else None,
                "train_runtime": summary.get("train_runtime") if isinstance(summary, dict) else None,
                "eval_time_seconds": metadata.get("eval_time_seconds"),
                "regression_failures": len(_broken_regression_task_ids(evaluation)),
            }
        )
    return sorted(rows, key=lambda row: (row.get("advisor_rank") is None, row.get("advisor_rank") or 999999))


def _candidate_summary(
    evaluation: CandidateEvaluation,
    active_checkpoint_after_decision: str,
    selection_details: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    candidate = evaluation.candidate
    metadata = _candidate_metadata(candidate)
    candidate_result = evaluation.candidate_result
    selection = selection_details.get(candidate.id, {})
    train_examples = [
        task for task in candidate.training_examples if task.split == "train"
    ]
    replay_examples = [
        task for task in candidate.training_examples if task.split == "regression"
    ]
    return {
        "candidate_name": candidate.id,
        "training_selection": metadata.get("training_selection", _training_selection(candidate)),
        "candidate_recipe": metadata.get("candidate_recipe"),
        "canonical_candidate_type": metadata.get("canonical_candidate_type"),
        "advisor_rank": metadata.get("advisor_rank"),
        "advisor_risk_score": metadata.get("advisor_risk_score"),
        "advisor_selection_score": metadata.get("advisor_selection_score"),
        "train_examples_used": len(train_examples),
        "replay_examples_used": len(replay_examples),
        "optimizer_steps": metadata.get("optimizer_steps"),
        "train_runtime": metadata.get("train_runtime", metadata.get("training_time_seconds")),
        "train_loss": metadata.get("train_loss"),
        "trainable_params": metadata.get("trainable_parameter_count"),
        "adapter_size": metadata.get("adapter_size_bytes"),
        "target_delta": candidate_result.target_delta,
        "holdout_delta": candidate_result.holdout_delta,
        "regression_delta": candidate_result.regression_delta,
        "eligible": selection.get("eligible", candidate_result.accepted),
        "weighted_score": selection.get("weighted_score", candidate_result.weighted_score),
        "selection_rank": selection.get("selection_rank"),
        "selected": selection.get("selected", False),
        "selection_reason": selection.get("selection_reason", ""),
        "decision": "accept" if candidate_result.accepted else "reject",
        "reject_reason": candidate_result.reject_reason,
        "timed_out": candidate_result.timed_out or bool(metadata.get("timed_out", False)),
        "active_checkpoint_after_decision": active_checkpoint_after_decision,
    }


def _timing_summary(result: dict[str, Any]) -> dict[str, Any]:
    summaries = [
        summary for summary in result.get("candidate_summaries", [])
        if isinstance(summary, dict)
    ]
    by_candidate = [
        {
            "candidate": summary.get("candidate_name"),
            "training_time": _optional_float(summary.get("train_runtime")) or 0.0,
            "eval_time": _eval_time_for_candidate(result, str(summary.get("candidate_name", ""))),
            "adapter_size": _optional_int(summary.get("adapter_size")) or 0,
        }
        for summary in summaries
    ]
    slowest = max(
        by_candidate,
        key=lambda row: float(row.get("training_time", 0.0)) + float(row.get("eval_time", 0.0)),
        default=None,
    )
    return {
        "total_runtime_seconds": result.get("total_runtime_seconds", 0.0),
        "training_time_by_candidate": {
            str(row["candidate"]): row["training_time"] for row in by_candidate
        },
        "eval_time_by_candidate": {
            str(row["candidate"]): row["eval_time"] for row in by_candidate
        },
        "slowest_candidate": slowest.get("candidate") if isinstance(slowest, dict) else None,
        "total_adapter_checkpoint_size": sum(int(row["adapter_size"]) for row in by_candidate),
    }


def _eval_time_for_candidate(result: dict[str, Any], candidate_id: str) -> float:
    for evaluation in result.get("candidate_evaluations", []):
        if not isinstance(evaluation, dict):
            continue
        candidate = evaluation.get("candidate", {})
        if not isinstance(candidate, dict) or str(candidate.get("id")) != candidate_id:
            continue
        metadata = candidate.get("metadata", {})
        if isinstance(metadata, dict):
            return _optional_float(metadata.get("eval_time_seconds")) or 0.0
    return 0.0


def _training_selection(candidate: Any) -> str:
    if any(task.split == "regression" for task in candidate.training_examples):
        return "target_plus_replay"
    return "target_only"


def _selection_details(
    evaluations: list[CandidateEvaluation],
    selected: CandidateEvaluation | None,
) -> dict[str, dict[str, Any]]:
    eligible = [item for item in evaluations if item.candidate_result.accepted]
    ranked = sorted(
        eligible,
        key=lambda item: (-item.candidate_result.weighted_score, evaluations.index(item)),
    )
    selected_id = selected.candidate.id if selected is not None else None
    details: dict[str, dict[str, Any]] = {}
    for evaluation in evaluations:
        result = evaluation.candidate_result
        rank = next(
            (index for index, item in enumerate(ranked, start=1) if item.candidate.id == evaluation.candidate.id),
            None,
        )
        is_selected = evaluation.candidate.id == selected_id
        details[evaluation.candidate.id] = {
            "eligible": result.accepted,
            "weighted_score": result.weighted_score,
            "selection_rank": rank,
            "selected": is_selected,
            "selection_reason": _selection_reason(evaluation, ranked, is_selected),
        }
    return details


def _selection_reason(
    evaluation: CandidateEvaluation,
    ranked: list[CandidateEvaluation],
    is_selected: bool,
) -> str:
    if not evaluation.candidate_result.accepted:
        reason = evaluation.candidate_result.reject_reason or "acceptance thresholds were not satisfied"
        return f"not eligible: {reason}"
    if not is_selected:
        winner = ranked[0] if ranked else None
        if winner is None:
            return "eligible but no candidate was selected"
        return f"eligible but not selected; lower selection rank than {winner.candidate.id}"
    if len(ranked) > 1 and ranked[0].candidate_result.weighted_score == ranked[1].candidate_result.weighted_score:
        return "selected because it was the first eligible candidate after equal weighted score"
    return "selected because it had the highest weighted score among eligible candidates"


def _lora_candidate_config(
    config: Phase1Config,
    grouped: dict[Any, list[Task]],
    run_checkpoint_dir: Path,
    candidate_id: str,
    generator_name: str,
) -> dict[str, Any]:
    base_generator = _lora_base_generator(generator_name)
    target_families = _target_families(config.adapter_config, grouped)
    output_root = Path(config.adapter_config.get("output_checkpoint_path", run_checkpoint_dir))
    candidate_overrides = {
        **_recipe_defaults(generator_name),
        **_candidate_overrides(config.adapter_config, generator_name),
    }
    adapter_config = {
        **config.adapter_config,
        **candidate_overrides,
        "output_checkpoint_path": str(output_root / candidate_id if output_root.name != candidate_id else output_root),
        "replay_ratio": 0.0 if base_generator == "naive_lora" else float(config.adapter_config.get("replay_ratio", 0.25)),
        "candidate_recipe": generator_name,
        "canonical_candidate_type": base_generator,
        "offset_delta": 0,
    }
    if base_generator == "naive_lora":
        adapter_config["rules"] = [
            {
                "type": "interfering_rule",
                "improve_family": family,
                "damage_family": _near_conflict_regression_family(grouped, family),
            }
            for family in target_families
        ]
    else:
        adapter_config["rules"] = [
            *[{"type": "pattern_rule", "family": family} for family in target_families],
            {
                "type": "replay_protected_rule",
                "protected_task_ids": [task.id for task in grouped["regression"]],
            },
        ]
    if bool(adapter_config.get("phase3b_harder_ranking", False)):
        adapter_config["rules"] = _phase3b_harder_rules(generator_name, grouped, target_families)
    return adapter_config


def _phase3b_harder_rules(
    generator_name: str,
    grouped: dict[Any, list[Task]],
    target_families: list[str],
) -> list[dict[str, Any]]:
    regression = grouped["regression"]
    conflict_for = {
        family: _near_conflict_regression_family(grouped, family)
        for family in target_families
    }
    if generator_name == "naive_lora_medium_lr":
        return [
            {
                "type": "interfering_rule",
                "improve_family": family,
                "damage_family": conflict_for[family],
            }
            for family in target_families[:2]
        ]
    if generator_name == "replay_lora_low_replay":
        return [
            {"type": "replay_protected_rule", "protected_task_ids": [task.id for task in regression[:2]]},
            *[{"type": "pattern_rule", "family": family} for family in target_families[:2]],
            {
                "type": "interfering_rule",
                "improve_family": target_families[0],
                "damage_family": conflict_for[target_families[1]],
                "improve_splits": [],
            },
        ]
    if generator_name == "replay_lora_medium_replay":
        return [
            {"type": "replay_protected_rule", "protected_task_ids": [task.id for task in regression[:6]]},
            *[{"type": "pattern_rule", "family": family} for family in target_families[:2]],
        ]
    if generator_name == "replay_lora_high_replay":
        return [
            {"type": "replay_protected_rule", "protected_task_ids": [task.id for task in regression]},
            {"type": "pattern_rule", "family": target_families[0]},
        ]
    if generator_name == "replay_lora_high_lr":
        return [
            {"type": "replay_protected_rule", "protected_task_ids": [task.id for task in regression[:3]]},
            *[{"type": "pattern_rule", "family": family} for family in target_families],
            {
                "type": "interfering_rule",
                "improve_family": target_families[0],
                "damage_family": conflict_for[target_families[-1]],
                "improve_splits": [],
            },
        ]
    if generator_name == "rank4_lora":
        return [
            {"type": "replay_protected_rule", "protected_task_ids": [task.id for task in regression[:8]]},
            *[{"type": "pattern_rule", "family": family} for family in target_families],
        ]
    return [
        *[{"type": "pattern_rule", "family": family} for family in target_families],
        {"type": "replay_protected_rule", "protected_task_ids": [task.id for task in regression]},
    ]


def _lora_base_generator(generator_name: str) -> str:
    return LORA_RECIPE_BASE_TYPES[generator_name]


def _recipe_defaults(generator_name: str) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "naive_lora": {"training_selection": "target_only", "max_replay_examples": 0},
        "naive_lora_low_lr": {"training_selection": "target_only", "learning_rate": 0.0001, "max_replay_examples": 0},
        "naive_lora_medium_lr": {"training_selection": "target_only", "learning_rate": 0.0002, "max_replay_examples": 0},
        "naive_lora_high_lr": {"training_selection": "target_only", "learning_rate": 0.0008, "max_replay_examples": 0},
        "replay_lora": {"training_selection": "target_plus_replay"},
        "replay_lora_low_replay": {"training_selection": "target_plus_replay", "max_replay_examples": 4},
        "replay_lora_medium_replay": {"training_selection": "target_plus_replay", "max_replay_examples": 8},
        "replay_lora_high_replay": {"training_selection": "target_plus_replay", "max_replay_examples": 12},
        "replay_lora_low_lr": {"training_selection": "target_plus_replay", "learning_rate": 0.0001},
        "replay_lora_high_lr": {"training_selection": "target_plus_replay", "learning_rate": 0.0008},
        "rank2_lora": {"training_selection": "target_plus_replay", "rank": 2},
        "rank4_lora": {"training_selection": "target_plus_replay", "rank": 4},
        "synthetic_replay_lora_stub": {
            "training_selection": "target_plus_replay",
            "max_replay_examples": 8,
            "synthetic_replay_enabled": True,
        },
    }
    return dict(defaults.get(generator_name, {}))


def _target_families(adapter_config: dict[str, Any], grouped: dict[Any, list[Task]]) -> list[str]:
    configured = adapter_config.get("target_families")
    if isinstance(configured, list) and configured:
        return [str(item) for item in configured]
    return [str(adapter_config.get("target_family", _target_family(grouped)))]


def _candidate_overrides(adapter_config: dict[str, Any], generator_name: str) -> dict[str, Any]:
    all_overrides = adapter_config.get("candidate_overrides", {})
    if not isinstance(all_overrides, dict):
        return {}
    overrides = all_overrides.get(generator_name, {})
    return dict(overrides) if isinstance(overrides, dict) else {}


def _target_family(grouped: dict[Any, list[Task]]) -> str:
    for task in grouped["train"] + grouped["target_eval"] + grouped["holdout"]:
        if task.family:
            return task.family
    return "general"


def _first_cross_family_regression_family(grouped: dict[Any, list[Task]], target_family: str) -> str:
    for task in grouped["regression"]:
        if task.family != target_family:
            return task.family
    return target_family


def _near_conflict_regression_family(grouped: dict[Any, list[Task]], target_family: str) -> str:
    for task in grouped["regression"]:
        if task.metadata.get("near_conflict") == target_family:
            return task.family
    return _first_cross_family_regression_family(grouped, target_family)


def _ensure_unique_candidate_id(candidate: Any, ledger: CheckpointLedger) -> Any:
    if not any(record.checkpoint_id == candidate.id for record in ledger.records):
        return candidate
    index = 2
    while any(record.checkpoint_id == f"{candidate.id}-attempt-{index}" for record in ledger.records):
        index += 1
    return replace(candidate, id=f"{candidate.id}-attempt-{index}")


def _ensure_unique_candidate_ids(candidates: list[Any], ledger: CheckpointLedger) -> list[Any]:
    unique: list[Any] = []
    seen = {record.checkpoint_id for record in ledger.records}
    for candidate in candidates:
        if candidate.id not in seen:
            unique.append(candidate)
            seen.add(candidate.id)
            continue
        index = 2
        while f"{candidate.id}-attempt-{index}" in seen:
            index += 1
        next_candidate = replace(candidate, id=f"{candidate.id}-attempt-{index}")
        unique.append(next_candidate)
        seen.add(next_candidate.id)
    return unique


def _materialize_candidate_adapter(candidate: Any, new_adapter: Any, run_checkpoint_dir: Path) -> Path:
    candidate_dir = run_checkpoint_dir / candidate.id
    if candidate.update_type == "fake_adapter":
        adapter_path = candidate_dir / "adapter.json"
        save_adapter_checkpoint(new_adapter, adapter_path)
        return adapter_path

    adapter_path = Path(candidate.metadata.get("adapter_path", candidate_dir))
    if not adapter_path.exists():
        raise FileNotFoundError(f"Candidate adapter was not saved: {adapter_path}")
    return adapter_path


def _build_result_payload(
    config: Phase1Config,
    start_record: CheckpointRecord,
    selected: CandidateEvaluation,
    all_evaluations: list[CandidateEvaluation],
    selection_details: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    candidate = selected.candidate
    candidate_result = selected.candidate_result
    eval_results = selected.eval_results
    aggregate = selected.aggregate
    target = aggregate["target_eval"]
    regression = aggregate["regression"]
    holdout = aggregate["holdout"]
    return {
        "phase": "phase1_local_plasticity",
        "run_id": config.run_id,
        "seed": config.seed,
        "run": {
            "run_id": config.run_id,
            "seed": config.seed,
            "reset_run": config.reset_run,
            "fast_dev_run": config.fast_dev_run,
        },
        "fast_dev_run": config.fast_dev_run,
        "run_mode": _run_mode(config),
        "reset_run": config.reset_run,
        "active_policy": config.active_policy,
        "result_path": str(config.results_dir / "phase1" / f"{config.run_id}.json"),
        "benchmark_name": _benchmark_name(config.task_data_path),
        "evaluator": str(config.adapter_config.get("evaluator", "normalized_exact")),
        "starting_checkpoint_id": start_record.checkpoint_id,
        "starting_checkpoint_path": start_record.adapter_path,
        "parent_checkpoint_id": start_record.checkpoint_id,
        "candidate_checkpoint_id": candidate.id,
        "candidate_checkpoint_path": str(selected.adapter_path),
        "old_score": target["old_score"],
        "new_score": target["new_score"],
        "regression_score": regression["new_score"],
        "holdout_score": holdout["new_score"],
        "candidate_result": asdict(candidate_result),
        "candidate": candidate_to_json(candidate),
        "trainable_parameter_count": _candidate_metadata(candidate).get("trainable_parameter_count"),
        "adapter_size_bytes": _candidate_metadata(candidate).get("adapter_size_bytes"),
        "training_time_seconds": _candidate_metadata(candidate).get("training_time_seconds"),
        "eval_time_seconds": _candidate_metadata(candidate).get("eval_time_seconds"),
        "model_name_or_path": _candidate_metadata(candidate).get("model_name_or_path"),
        "device": _candidate_metadata(candidate).get("device"),
        "torch_dtype": _candidate_metadata(candidate).get("torch_dtype"),
        "selected_candidate_id": candidate.id if candidate_result.accepted else None,
        "candidate_evaluations": [
            {
                **candidate_evaluation_to_json(item),
                "selection": selection_details.get(item.candidate.id, {}),
            }
            for item in all_evaluations
        ],
        "aggregate": aggregate,
        "family_split_aggregate": _family_split_aggregate(eval_results_to_json(eval_results)),
        "eval_results": eval_results_to_json(eval_results),
        "thresholds": {
            "min_target_delta": config.min_target_delta,
            "min_holdout_score": config.min_holdout_score,
            "max_regression_drop": config.max_regression_drop,
            "target_weight": config.target_weight,
            "holdout_weight": config.holdout_weight,
            "regression_weight": config.regression_weight,
        },
        "decision": "pending",
        "checkpoint_path": None,
        "rollback_path": None,
        "rollback_performed": False,
    }


def _benchmark_name(task_data_path: Path) -> str:
    return task_data_path.name if task_data_path.suffix == "" else task_data_path.stem


def _best_rejected(evaluations: list[CandidateEvaluation]) -> CandidateEvaluation | None:
    if not evaluations:
        return None
    return max(evaluations, key=lambda item: item.candidate_result.weighted_score)


def _candidate_metadata(candidate: Any) -> dict[str, Any]:
    metadata = getattr(candidate, "metadata", {})
    return metadata if isinstance(metadata, dict) else {}


def _family_split_aggregate(eval_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in eval_results:
        grouped.setdefault((str(row.get("family", "unknown")), str(row.get("split", "unknown"))), []).append(row)
    rows: list[dict[str, Any]] = []
    for (family, split), items in sorted(grouped.items()):
        old_score = sum(float(item.get("old_score", 0.0)) for item in items) / len(items)
        new_score = sum(float(item.get("new_score", 0.0)) for item in items) / len(items)
        rows.append(
            {
                "family": family,
                "split": split,
                "count": len(items),
                "old_score": old_score,
                "new_score": new_score,
                "delta": new_score - old_score,
                "improvements": sum(1 for item in items if bool(item.get("improvement", False))),
                "regression_failures": sum(1 for item in items if bool(item.get("regression_failure", False))),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 local plasticity experiment.")
    parser.add_argument("--config", required=True, help="Path to Phase 1 config.")
    args, unknown = parser.parse_known_args()

    result = run_phase1(load_phase1_config(args.config, overrides=parse_cli_overrides(unknown)))
    print(
        "phase1 "
        f"run_id={result['run_id']} "
        f"decision={result['decision']} "
        f"target_delta={result['candidate_result']['target_delta']:.3f} "
        f"holdout_delta={result['candidate_result']['holdout_delta']:.3f} "
        f"regression_delta={result['candidate_result']['regression_delta']:.3f} "
        f"active={result['active_checkpoint_id']}"
    )


if __name__ == "__main__":
    main()
