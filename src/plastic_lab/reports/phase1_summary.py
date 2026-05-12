from __future__ import annotations

import argparse
import glob
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def load_results(results_glob: str) -> list[dict[str, Any]]:
    paths = sorted(glob.glob(results_glob))
    results: list[dict[str, Any]] = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["_source_path"] = path
        results.append(payload)
    if not results:
        raise FileNotFoundError(f"No Phase 1 result files matched: {results_glob}")
    return results


def pick_latest_result(results: list[dict[str, Any]]) -> dict[str, Any]:
    with_timestamps = [(result, _extract_timestamp(result)) for result in results]
    if any(timestamp is not None for _, timestamp in with_timestamps):
        return max(with_timestamps, key=lambda item: item[1] or datetime.min)[0]
    return max(results, key=lambda result: str(result.get("run_id", "")))


def generate_report(result: dict[str, Any]) -> str:
    run_id = _value(result, "run_id")
    decision = _value(result, "decision")
    has_multiple_candidates = _has_multiple_candidates(result)
    target_delta = _number(_nested(result, "candidate_result", "target_delta"))
    holdout_delta = _number(_nested(result, "candidate_result", "holdout_delta"))
    regression_delta = _number(_nested(result, "candidate_result", "regression_delta"))
    eval_results = _eval_results(result)

    lines = [
        f"# Phase 1 Local Plasticity Report: {run_id}",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Old target score | {_format_number(_value(result, 'old_score'))} |",
        f"| New target score | {_format_number(_value(result, 'new_score'))} |",
        f"| Holdout score | {_format_number(_value(result, 'holdout_score'))} |",
        f"| Regression score | {_format_number(_value(result, 'regression_score'))} |",
        f"| Target delta | {_format_number(target_delta)} |",
        f"| Holdout delta | {_format_number(holdout_delta)} |",
        f"| Regression delta | {_format_number(regression_delta)} |",
        f"| Decision | {decision} |",
        f"| Run mode | {_value(result, 'run_mode')} |",
        "",
        "## Family Results",
        "",
        "| Family | Count | Old score | New score | Delta | Improvements | Regression failures |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *_family_lines(eval_results),
        "",
        "## Family/Split Results",
        "",
        "| Family | Split | Count | Old score | New score | Delta | Improvements | Regression failures |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *_family_split_lines(result, eval_results),
        "",
        "## Candidate Search",
        "",
        "| Candidate | Training selection | Train examples | Replay examples | Optimizer steps | Train runtime | Train loss | Trainable params | Adapter size | Target delta | Holdout delta | Regression delta | Eligible | Weighted score | Selection rank | Selected | Decision | Reject reason | Selection reason | Active checkpoint after decision |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|",
        *_candidate_lines(result),
        "",
        "## Timing Summary",
        "",
        *_timing_lines(result),
        "",
        "## Interpretation",
        "",
        _target_sentence(target_delta, has_multiple_candidates),
        _holdout_sentence(holdout_delta, has_multiple_candidates),
        _regression_sentence(regression_delta, has_multiple_candidates),
        _decision_sentence(result, has_multiple_candidates),
        _split_reject_sentence(result, eval_results),
        "",
        "## Candidate Diagnostics",
        "",
        *_candidate_diagnostic_lines(result, eval_results),
        "",
        "## Checkpoint Behavior",
        "",
        f"- Run mode: `{_value(result, 'run_mode')}`",
        f"- Active policy: `{_value(result, 'active_policy')}`",
        f"- Starting checkpoint: `{_value(result, 'starting_checkpoint_id')}`",
        f"- Starting checkpoint path: `{_value(result, 'starting_checkpoint_path')}`",
        f"- Candidate checkpoint path: `{_value(result, 'candidate_checkpoint_path')}`",
        f"- Previous active checkpoint: `{_value(result, 'parent_checkpoint_id')}`",
        f"- Final active checkpoint: `{_value(result, 'active_checkpoint_id')}`",
        f"- Rollback occurred: `{_value(result, 'rollback_performed')}`",
        f"- Rollback path: `{_value(result, 'rollback_path')}`",
        "",
        "## Conclusion",
        "",
        _conclusion_sentence(result),
        "",
    ]
    return "\n".join(lines)


def write_report(markdown: str, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def build_report(results_glob: str, out_path: str | Path) -> Path:
    latest = pick_latest_result(load_results(results_glob))
    return write_report(generate_report(latest), out_path)


def _extract_timestamp(result: dict[str, Any]) -> datetime | None:
    candidates = [
        result.get("timestamp"),
        result.get("created_at"),
        _nested(result, "candidate", "created_at"),
    ]
    for value in candidates:
        if not value:
            continue
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            continue
    return None


def _target_sentence(delta: float | None, selected_context: bool = False) -> str:
    subject = "The selected candidate" if selected_context else "The candidate"
    if delta is None:
        return "Target behavior could not be interpreted because target delta is missing."
    if delta > 0:
        return f"{subject} improved target behavior by {_format_number(delta)}."
    if delta == 0:
        return f"{subject} did not change target behavior."
    return f"{subject} damaged target behavior by {_format_number(abs(delta))}."


def _holdout_sentence(delta: float | None, selected_context: bool = False) -> str:
    subject = "The selected candidate" if selected_context else "The candidate"
    if delta is None:
        return "Holdout generalization could not be interpreted because holdout delta is missing."
    if delta > 0:
        return f"{subject} generalized to holdout tasks with a holdout delta of {_format_number(delta)}."
    if delta == 0:
        return f"{subject} did not change holdout performance."
    return f"{subject} hurt holdout performance by {_format_number(abs(delta))}."


def _regression_sentence(delta: float | None, selected_context: bool = False) -> str:
    subject = "The selected candidate" if selected_context else "The candidate"
    if delta is None:
        return "Regression impact could not be interpreted because regression delta is missing."
    if delta < 0:
        return f"{subject} damaged regression behavior by {_format_number(abs(delta))}."
    if delta == 0:
        return f"{subject} preserved regression behavior."
    return f"{subject} improved regression behavior by {_format_number(delta)}."


def _decision_sentence(result: dict[str, Any], selected_context: bool = False) -> str:
    decision = str(result.get("decision", "unknown"))
    reject_reason = _nested(result, "candidate_result", "reject_reason")
    subject = "The selected candidate" if selected_context else "The candidate"
    if decision == "accept":
        return f"{subject} was accepted because it satisfied the configured target, holdout, and regression thresholds."
    if decision == "reject":
        reason = reject_reason or "the configured acceptance thresholds were not satisfied"
        return f"{subject} was rejected because {reason}."
    return "The candidate decision is missing or unknown."


def _split_reject_sentence(result: dict[str, Any], eval_results: list[dict[str, Any]]) -> str:
    if result.get("decision") != "reject":
        return "No reject split diagnosis is needed for an accepted candidate."
    broken_regression = _broken_regression_tasks(eval_results)
    if broken_regression:
        names = ", ".join(str(task.get("task_id", "unknown")) for task in broken_regression)
        return f"Short reject reason: regression split failed on {names}."
    target_delta = _number(_nested(result, "candidate_result", "target_delta"))
    holdout_delta = _number(_nested(result, "candidate_result", "holdout_delta"))
    if target_delta is not None and target_delta <= 0:
        return "Short reject reason: target_eval split did not improve."
    if holdout_delta is not None and holdout_delta < 0:
        return "Short reject reason: holdout split degraded."
    return "Short reject reason: acceptance thresholds were not satisfied."


def _conclusion_sentence(result: dict[str, Any]) -> str:
    if result.get("decision") in {"accept", "reject"}:
        return "The Phase 1 protocol worked: the candidate was evaluated old-vs-new, decided by thresholds, and checkpoint state was updated rollback-safely."
    return "The Phase 1 protocol produced a report, but the decision field is missing so the run should be inspected manually."


def _eval_results(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = result.get("eval_results", [])
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _has_multiple_candidates(result: dict[str, Any]) -> bool:
    evaluations = result.get("candidate_evaluations")
    if isinstance(evaluations, list) and len(evaluations) > 1:
        return True
    summaries = result.get("candidate_summaries")
    return isinstance(summaries, list) and len(summaries) > 1


def _candidate_diagnostic_lines(
    result: dict[str, Any],
    fallback_eval_results: list[dict[str, Any]],
) -> list[str]:
    evaluations = result.get("candidate_evaluations")
    if isinstance(evaluations, list) and evaluations:
        lines: list[str] = []
        selected_id = result.get("selected_candidate_id")
        for evaluation in evaluations:
            if not isinstance(evaluation, dict):
                continue
            candidate = evaluation.get("candidate", {})
            candidate_result = evaluation.get("candidate_result", {})
            eval_results = evaluation.get("eval_results", [])
            if not isinstance(candidate, dict):
                candidate = {}
            if not isinstance(candidate_result, dict):
                candidate_result = {}
            if not isinstance(eval_results, list):
                eval_results = []
            candidate_id = str(candidate.get("id", candidate_result.get("candidate_id", "unknown")))
            role = "selected candidate diagnostics" if candidate_id == selected_id else "rejected candidate diagnostics"
            lines.extend(_single_candidate_diagnostic_lines(candidate_id, role, candidate_result, eval_results))
        return lines
    candidate_id = str(_nested(result, "candidate_result", "candidate_id") or result.get("candidate_checkpoint_id", "unknown"))
    candidate_result = result.get("candidate_result", {})
    if not isinstance(candidate_result, dict):
        candidate_result = {}
    return _single_candidate_diagnostic_lines(candidate_id, "selected candidate diagnostics", candidate_result, fallback_eval_results)


def _single_candidate_diagnostic_lines(
    candidate_id: str,
    role: str,
    candidate_result: dict[str, Any],
    eval_results: list[dict[str, Any]],
) -> list[str]:
    lines = [
        f"### `{candidate_id}`",
        "",
        f"Role: {role}.",
        _candidate_reject_split_sentence(candidate_result, eval_results),
        "",
        "#### Improved Target Tasks",
        "",
        *_task_lines(_top_improved_targets(eval_results), "No improved target tasks were recorded."),
        "",
        "#### Improved Holdout Tasks",
        "",
        *_task_lines(_improved_holdout_tasks(eval_results), "No improved holdout tasks were recorded."),
        "",
        "#### Broken Regression Tasks",
        "",
        *_task_lines(_broken_regression_tasks(eval_results), "No broken regression tasks were recorded."),
        "",
        "#### Unchanged Tasks",
        "",
        *_task_lines(_unchanged_tasks(eval_results), "No unchanged tasks were recorded."),
        "",
    ]
    return lines


def _candidate_reject_split_sentence(candidate_result: dict[str, Any], eval_results: list[dict[str, Any]]) -> str:
    accepted = candidate_result.get("accepted")
    if accepted is True:
        return "Reject split diagnosis: candidate was eligible, so no reject split diagnosis is needed."
    broken = _broken_regression_tasks(eval_results)
    if broken:
        names = ", ".join(str(task.get("task_id", "unknown")) for task in broken)
        return f"Reject split diagnosis: regression split failed on {names}."
    reason = candidate_result.get("reject_reason")
    if reason:
        return f"Reject split diagnosis: {reason}."
    return "Reject split diagnosis: no candidate-specific reject reason was recorded."


def _candidate_lines(result: dict[str, Any]) -> list[str]:
    summaries = result.get("candidate_summaries")
    if isinstance(summaries, list) and summaries:
        return [_candidate_summary_line(row) for row in summaries if isinstance(row, dict)]
    evaluations = result.get("candidate_evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        candidate_id = _nested(result, "candidate_result", "candidate_id") or result.get("candidate_checkpoint_id", "unknown")
        return [_candidate_line(str(candidate_id), {}, result.get("candidate_result", {}) if isinstance(result.get("candidate_result"), dict) else {})]
    lines: list[str] = []
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            continue
        candidate = evaluation.get("candidate", {})
        candidate_result = evaluation.get("candidate_result", {})
        candidate_id = candidate.get("id", "unknown") if isinstance(candidate, dict) else "unknown"
        lines.append(
            _candidate_line(
                str(candidate_id),
                candidate if isinstance(candidate, dict) else {},
                candidate_result if isinstance(candidate_result, dict) else {},
            )
        )
    return lines or ["| unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown |"]


def _candidate_summary_line(summary: dict[str, Any]) -> str:
    return (
        f"| `{summary.get('candidate_name', 'unknown')}` "
        f"| {summary.get('training_selection', 'unknown')} "
        f"| {_format_int(summary.get('train_examples_used'))} "
        f"| {_format_int(summary.get('replay_examples_used'))} "
        f"| {_format_int(summary.get('optimizer_steps'))} "
        f"| {_format_number(summary.get('train_runtime'))} "
        f"| {_format_number(summary.get('train_loss'))} "
        f"| {_format_int(summary.get('trainable_params'))} "
        f"| {_format_int(summary.get('adapter_size'))} "
        f"| {_format_number(summary.get('target_delta'))} "
        f"| {_format_number(summary.get('holdout_delta'))} "
        f"| {_format_number(summary.get('regression_delta'))} "
        f"| {summary.get('eligible', 'unknown')} "
        f"| {_format_number(summary.get('weighted_score'))} "
        f"| {_format_int(summary.get('selection_rank'))} "
        f"| {summary.get('selected', 'unknown')} "
        f"| {summary.get('decision', 'unknown')} "
        f"| {summary.get('reject_reason', '') or ''} "
        f"| {summary.get('selection_reason', '') or ''} "
        f"| `{summary.get('active_checkpoint_after_decision', 'unknown')}` |"
    )


def _candidate_line(candidate_id: str, candidate: dict[str, Any], candidate_result: dict[str, Any]) -> str:
    examples = candidate.get("training_examples", [])
    if not isinstance(examples, list):
        examples = []
    train_examples = [row for row in examples if isinstance(row, dict) and row.get("split") == "train"]
    replay_examples = [row for row in examples if isinstance(row, dict) and row.get("split") == "regression"]
    metadata = candidate.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    decision = "accept" if candidate_result.get("accepted") is True else "reject"
    return _candidate_summary_line(
        {
            "candidate_name": candidate_id,
            "training_selection": "target_plus_replay" if replay_examples else "target_only",
            "train_examples_used": len(train_examples),
            "replay_examples_used": len(replay_examples),
            "optimizer_steps": metadata.get("optimizer_steps"),
            "train_runtime": metadata.get("train_runtime", metadata.get("training_time_seconds")),
            "train_loss": metadata.get("train_loss"),
            "trainable_params": metadata.get("trainable_parameter_count"),
            "adapter_size": metadata.get("adapter_size_bytes"),
            "target_delta": candidate_result.get("target_delta"),
            "holdout_delta": candidate_result.get("holdout_delta"),
            "regression_delta": candidate_result.get("regression_delta"),
            "eligible": candidate_result.get("accepted", "unknown"),
            "weighted_score": candidate_result.get("weighted_score"),
            "selection_rank": None,
            "selected": False,
            "decision": decision,
            "reject_reason": candidate_result.get("reject_reason", ""),
            "selection_reason": "",
            "active_checkpoint_after_decision": "unknown",
        }
    )


def _timing_lines(result: dict[str, Any]) -> list[str]:
    timing = result.get("timing_summary")
    if not isinstance(timing, dict):
        timing = _derive_timing_summary(result)
    lines = [
        f"- Total runtime: `{_format_number(timing.get('total_runtime_seconds'))}` seconds",
        f"- Slowest candidate: `{timing.get('slowest_candidate', 'unknown')}`",
        f"- Total adapter checkpoint size: `{_format_int(timing.get('total_adapter_checkpoint_size'))}` bytes",
        "",
        "| Candidate | Training time | Eval time |",
        "|---|---:|---:|",
    ]
    training = timing.get("training_time_by_candidate", {})
    evals = timing.get("eval_time_by_candidate", {})
    if not isinstance(training, dict):
        training = {}
    if not isinstance(evals, dict):
        evals = {}
    for candidate in sorted(set(training) | set(evals)):
        lines.append(f"| `{candidate}` | {_format_number(training.get(candidate))} | {_format_number(evals.get(candidate))} |")
    return lines


def _derive_timing_summary(result: dict[str, Any]) -> dict[str, Any]:
    summaries = [row for row in result.get("candidate_summaries", []) if isinstance(row, dict)]
    training = {str(row.get("candidate_name")): row.get("train_runtime") for row in summaries}
    sizes = [int(row.get("adapter_size") or 0) for row in summaries]
    slowest = max(training, key=lambda key: float(training.get(key) or 0.0), default=None)
    return {
        "total_runtime_seconds": result.get("total_runtime_seconds"),
        "training_time_by_candidate": training,
        "eval_time_by_candidate": {},
        "slowest_candidate": slowest,
        "total_adapter_checkpoint_size": sum(sizes),
    }


def _family_lines(eval_results: list[dict[str, Any]]) -> list[str]:
    if not eval_results:
        return ["| unknown | 0 | unknown | unknown | unknown | 0 | 0 |"]
    by_family: dict[str, list[dict[str, Any]]] = {}
    for row in eval_results:
        by_family.setdefault(str(row.get("family", "unknown")), []).append(row)
    lines: list[str] = []
    for family in sorted(by_family):
        rows = by_family[family]
        old_score = sum(_number(row.get("old_score")) or 0.0 for row in rows) / len(rows)
        new_score = sum(_number(row.get("new_score")) or 0.0 for row in rows) / len(rows)
        improvements = sum(1 for row in rows if _is_improvement(row))
        regression_failures = sum(1 for row in rows if _is_regression_failure(row))
        lines.append(
            f"| `{family}` | {len(rows)} | {_format_number(old_score)} | {_format_number(new_score)} | "
            f"{_format_number(new_score - old_score)} | {improvements} | {regression_failures} |"
        )
    return lines


def _family_split_lines(result: dict[str, Any], eval_results: list[dict[str, Any]]) -> list[str]:
    aggregate = result.get("family_split_aggregate")
    if isinstance(aggregate, list) and aggregate:
        return [
            (
                f"| `{row.get('family', 'unknown')}` | {row.get('split', 'unknown')} | "
                f"{_format_int(row.get('count'))} | {_format_number(row.get('old_score'))} | "
                f"{_format_number(row.get('new_score'))} | {_format_number(row.get('delta'))} | "
                f"{_format_int(row.get('improvements'))} | {_format_int(row.get('regression_failures'))} |"
            )
            for row in aggregate
            if isinstance(row, dict)
        ]
    if not eval_results:
        return ["| unknown | unknown | 0 | unknown | unknown | unknown | 0 | 0 |"]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in eval_results:
        grouped.setdefault((str(row.get("family", "unknown")), str(row.get("split", "unknown"))), []).append(row)
    lines: list[str] = []
    for (family, split), rows in sorted(grouped.items()):
        old_score = sum(_number(row.get("old_score")) or 0.0 for row in rows) / len(rows)
        new_score = sum(_number(row.get("new_score")) or 0.0 for row in rows) / len(rows)
        improvements = sum(1 for row in rows if _is_improvement(row))
        regression_failures = sum(1 for row in rows if _is_regression_failure(row))
        lines.append(
            f"| `{family}` | {split} | {len(rows)} | {_format_number(old_score)} | "
            f"{_format_number(new_score)} | {_format_number(new_score - old_score)} | "
            f"{improvements} | {regression_failures} |"
        )
    return lines


def _top_improved_targets(eval_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    improved = [
        row
        for row in eval_results
        if row.get("split") == "target_eval" and _is_improvement(row)
    ]
    return sorted(improved, key=lambda row: _number(row.get("delta")) or 0.0, reverse=True)[:5]


def _improved_holdout_tasks(eval_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    improved = [
        row
        for row in eval_results
        if row.get("split") == "holdout" and _is_improvement(row)
    ]
    return sorted(improved, key=lambda row: _number(row.get("delta")) or 0.0, reverse=True)[:5]


def _broken_regression_tasks(eval_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in eval_results
        if row.get("split") == "regression" and _is_regression_failure(row)
    ]


def _unchanged_tasks(eval_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in eval_results
        if _number(row.get("delta")) == 0.0 and not bool(row.get("changed_behavior", False))
    ]


def _task_lines(tasks: list[dict[str, Any]], empty: str) -> list[str]:
    if not tasks:
        return [empty]
    return [_format_task_line(task) for task in tasks]


def _format_task_line(task: dict[str, Any]) -> str:
    return (
        f"- `{task.get('task_id', 'unknown')}` ({task.get('split', 'unknown')}): "
        f"old=`{task.get('old_output', 'unknown')}`, "
        f"new=`{task.get('new_output', 'unknown')}`, "
        f"expected=`{task.get('expected_output', 'unknown')}`, "
        f"delta={_format_number(task.get('delta'))}"
    )


def _is_improvement(task: dict[str, Any]) -> bool:
    if "improvement" in task:
        return bool(task["improvement"])
    delta = _number(task.get("delta"))
    if delta is not None:
        return delta > 0
    old_score = _number(task.get("old_score"))
    new_score = _number(task.get("new_score"))
    return old_score is not None and new_score is not None and new_score > old_score


def _is_regression_failure(task: dict[str, Any]) -> bool:
    if "regression_failure" in task:
        return bool(task["regression_failure"])
    delta = _number(task.get("delta"))
    if delta is not None:
        return delta < 0
    old_score = _number(task.get("old_score"))
    new_score = _number(task.get("new_score"))
    return old_score is not None and new_score is not None and new_score < old_score


def _nested(payload: dict[str, Any], *keys: str) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _value(payload: dict[str, Any], key: str) -> Any:
    value = payload.get(key)
    if value is None or value == "":
        return "unknown"
    return value


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_number(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "unknown"
    return f"{number:.3f}"


def _format_int(value: Any) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Markdown report for the latest Phase 1 result.")
    parser.add_argument("--results-glob", required=True, help="Glob matching Phase 1 result JSON files.")
    parser.add_argument("--out", required=True, help="Markdown output path.")
    args = parser.parse_args()

    path = build_report(args.results_glob, args.out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
