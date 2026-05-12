from __future__ import annotations

import json
import uuid
from pathlib import Path

from plastic_lab.config import load_phase1_config
from plastic_lab.experiments.phase1_local_plasticity import run_phase1
from plastic_lab.reports.phase3b_harder_symbolic_ranking import aggregate_results, generate_markdown
from plastic_lab.tasks import load_tasks, tasks_by_split


PHASE3B_RECIPES = [
    "naive_lora_medium_lr",
    "replay_lora_low_replay",
    "replay_lora_medium_replay",
    "replay_lora_high_replay",
    "replay_lora_high_lr",
    "rank4_lora",
]


def test_phase3b_harder_symbolic_tasks_have_near_conflicts() -> None:
    grouped = tasks_by_split(load_tasks("data/benchmarks/phase3b_harder_symbolic"))

    assert len(grouped["train"]) == 9
    assert len(grouped["target_eval"]) == 6
    assert len(grouped["holdout"]) == 6
    assert len(grouped["regression"]) == 10
    assert {task.family for task in grouped["target_eval"]} == {"uppercase", "reverse", "prefix_x"}
    assert all(task.metadata.get("near_conflict") for task in grouped["regression"])


def test_phase3b_config_is_cpu_friendly_and_observational() -> None:
    config = load_phase1_config("configs/phase3b_harder_symbolic_ranking_fast.yaml")

    assert config.trainer == "peft"
    assert config.task_data_path.as_posix() == "data/benchmarks/phase3b_harder_symbolic"
    assert config.candidate_generators == PHASE3B_RECIPES
    assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
    assert config.adapter_config["local_files_only"] is True
    assert config.adapter_config["device"] == "cpu"
    assert config.adapter_config["max_steps"] == 4
    assert config.adapter_config["max_seq_length"] == 256
    assert config.adapter_config["max_new_tokens"] == 128
    assert config.adapter_config["phase3b_harder_ranking"] is True
    assert config.adapter_config["dry_run_pruning"] is False
    assert config.phase2_advisor["enabled"] is True


def test_phase3b_fake_run_produces_non_tied_candidate_results() -> None:
    config = load_phase1_config(_write_phase3b_fake_config())

    result = run_phase1(config)
    triples = {
        (
            item["candidate_result"]["target_delta"],
            item["candidate_result"]["holdout_delta"],
            item["candidate_result"]["regression_delta"],
        )
        for item in result["candidate_evaluations"]
    }

    assert len(result["candidate_evaluations"]) == len(PHASE3B_RECIPES)
    assert len(triples) > 1
    assert all(item["candidate"]["metadata"]["advisor_pruned"] is False for item in result["candidate_evaluations"])
    assert any(item["candidate_result"]["regression_delta"] < 0 for item in result["candidate_evaluations"])
    assert result["decision"] in {"accept", "reject"}


def test_phase3_fast_dev_run_caps_candidates_and_budgets() -> None:
    config = load_phase1_config(_write_phase3b_fake_config(fast_dev_run=True))

    result = run_phase1(config)
    evaluations = result["candidate_evaluations"]

    assert result["fast_dev_run"] is True
    assert result["run"]["fast_dev_run"] is True
    assert len(evaluations) == 3
    assert all(len(item["eval_results"]) <= 6 for item in evaluations)
    assert all(item["candidate"]["adapter_config"]["max_steps"] == 2 for item in evaluations)
    assert all(item["candidate"]["adapter_config"]["max_new_tokens"] == 32 for item in evaluations)
    assert "timing_summary" in result
    assert result["phase2_candidate_outcome_log_path"]
    assert result["decision"] in {"accept", "reject"}


def test_phase3b_report_metrics_and_sections() -> None:
    metrics = aggregate_results([_fixture_result()])
    markdown = generate_markdown(metrics)

    assert metrics["run_count"] == 1
    assert metrics["candidate_count"] == 3
    assert metrics["advisor_top3_contains_winner_rate"] == 1.0
    assert metrics["all_candidates_tie_cases"] == []
    assert metrics["why_advisor_missed_winner"]
    labels = metrics["why_advisor_missed_winner"][0]["diagnostic_labels"]
    assert "overtrusted_replay" in labels
    assert "undervalued_capacity" in labels
    assert "missed_regression_risk" in labels
    assert "Candidate Recipe Summary" in markdown
    assert "Advisor Rank Vs Actual Rank" in markdown
    assert "Missed Winner Cases" in markdown
    assert "Cases Where All Candidates Tie" in markdown
    assert "Cost/Time By Recipe" in markdown
    assert "Timing Summary" in markdown
    assert "Why advisor missed the winner" in markdown
    assert "overtrusted_replay" in markdown
    assert metrics["timing_summary"]["wall_clock_runtime"] is None
    assert metrics["timing_summary"]["total_training_time"] > 0
    assert metrics["timing_summary"]["total_measured_candidate_time"] > 0
    assert "Wall-clock runtime: `not recorded`" in markdown
    assert "Total measured candidate time" in markdown


def test_phase3b_report_detects_all_candidate_ties() -> None:
    result = _fixture_result()
    for evaluation in result["candidate_evaluations"]:
        evaluation["candidate_result"]["target_delta"] = 1.0
        evaluation["candidate_result"]["holdout_delta"] = 1.0
        evaluation["candidate_result"]["regression_delta"] = 0.0

    metrics = aggregate_results([result])

    assert metrics["all_candidates_tie_cases"] == [
        {"run_id": "phase3b_fixture", "candidate_count": 3, "shared_delta": [1.0, 1.0, 0.0]}
    ]


def _write_phase3b_fake_config(fast_dev_run: bool = False) -> Path:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    path = root / "phase3b_fake.yaml"
    payload = {
        "run": {"run_id": f"phase3b-test-{uuid.uuid4().hex}", "seed": 5, "reset_run": True, "fast_dev_run": fast_dev_run},
        "checkpoint": {"active_policy": "fresh_base"},
        "task_file": "data/benchmarks/phase3b_harder_symbolic",
        "results_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "initial_checkpoint_id": "base",
        "trainer": "fake",
        "candidate_generators": PHASE3B_RECIPES,
        "phase3a_candidate_expansion": True,
        "phase3b_harder_ranking": True,
        "dry_run_pruning": False,
        "target_families": ["uppercase", "reverse", "prefix_x"],
        "rank": 2,
        "alpha": 4,
        "learning_rate": 0.0002,
        "max_train_examples": 4,
        "max_replay_examples": 4,
        "max_eval_examples_per_split": 10,
        "max_steps": 8,
        "max_new_tokens": 128,
        "min_target_delta": 0.05,
        "min_holdout_score": 0.0,
        "max_regression_drop": 1.0,
        "target_weight": 1.0,
        "holdout_weight": 0.5,
        "regression_weight": 1.0,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _fixture_result() -> dict:
    return {
        "run_id": "phase3b_fixture",
        "benchmark_name": "phase3b_harder_symbolic",
        "candidate_evaluations": [
            _candidate("replay_lora_low_replay", rank=1, selected=False, eligible=False, deltas=(0.8, 0.7, -0.3), replay=2, predicted_regress=False),
            _candidate("replay_lora_medium_replay", rank=2, selected=False, eligible=True, deltas=(0.8, 0.6, 0.0), replay=4),
            _candidate("rank4_lora", rank=3, selected=True, eligible=True, deltas=(1.0, 0.8, 0.0), replay=4, rank_value=4),
        ],
    }


def _candidate(
    recipe: str,
    rank: int,
    selected: bool,
    eligible: bool,
    deltas: tuple[float, float, float],
    replay: int = 4,
    rank_value: int = 2,
    predicted_regress: bool | None = None,
) -> dict:
    predicted_regress = deltas[2] < 0 if predicted_regress is None else predicted_regress
    return {
        "candidate": {
            "id": f"phase3b_fixture-{recipe}",
            "metadata": {
                "candidate_recipe": recipe,
                "lora_rank": rank_value,
                "lora_rank_bucket": f"rank{rank_value}",
                "replay_examples_used": replay,
                "replay_regression_family_coverage_ratio": replay / 10,
                "replay_quality_score_v0": 1.0 if replay else 0.0,
                "learning_rate": 0.0008 if "high_lr" in recipe else 0.0002,
                "advisor_rank": rank,
                "advisor_risk_score": 0.8 if deltas[2] < 0 else 0.2,
                "advisor_selection_score": 1.0 / rank,
                "predicted_will_regress": predicted_regress,
                "predicted_will_be_accepted": eligible,
                "predicted_will_be_selected": selected,
                "training_time_seconds": 2.0 * rank,
                "eval_time_seconds": 0.1 * rank,
            },
        },
        "candidate_result": {
            "target_delta": deltas[0],
            "holdout_delta": deltas[1],
            "regression_delta": deltas[2],
            "accepted": eligible,
            "reject_reason": "" if eligible else "regression_drop_exceeded",
        },
        "selection": {"eligible": eligible, "selected": selected, "selection_rank": 1 if selected else None},
        "eval_results": [{"split": "regression", "regression_failure": deltas[2] < 0}],
    }
