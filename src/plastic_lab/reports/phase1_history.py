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
    return sorted(results, key=_sort_key)


def generate_history_report(results: list[dict[str, Any]]) -> str:
    ordered = sorted(results, key=_sort_key)
    lines = [
        "# Phase 1 Run History",
        "",
        "## Runs",
        "",
        "| Run ID | Timestamp | Mode | Starting checkpoint | Selected candidate | Decision | Target score/delta | Holdout score/delta | Regression score/delta | Final active checkpoint | Rollback | Reject reason |",
        "|---|---|---|---|---|---|---:|---:|---:|---|---:|---|",
        *[_run_line(result) for result in ordered],
        "",
        "## Timeline",
        "",
        "### Accepted Updates",
        "",
        *_accepted_lines(ordered),
        "",
        "### Rejected Updates",
        "",
        *_rejected_lines(ordered),
        "",
        "### Candidate Budget Summary",
        "",
        "| Run ID | Candidate | Training selection | Train examples | Replay examples | Optimizer steps | Train runtime | Train loss | Trainable params | Adapter size | Target delta | Holdout delta | Regression delta | Decision | Reject reason | Active checkpoint after decision |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        *_candidate_budget_lines(ordered),
        "",
        "### Checkpoint Lineage",
        "",
        *_lineage_lines(ordered),
        "",
        "### Cumulative Target/Holdout/Regression Trend",
        "",
        "| Step | Run ID | Target score | Holdout score | Regression score | Target delta | Holdout delta | Regression delta |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
        *[_trend_line(index, result) for index, result in enumerate(ordered, start=1)],
        "",
    ]
    return "\n".join(lines)


def build_report(results_glob: str, out_path: str | Path) -> Path:
    markdown = generate_history_report(load_results(results_glob))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def _run_line(result: dict[str, Any]) -> str:
    return (
        f"| `{_value(result, 'run_id')}` "
        f"| {_timestamp_text(result)} "
        f"| {_value(result, 'run_mode')} "
        f"| `{_value(result, 'starting_checkpoint_id')}` "
        f"| `{_value(result, 'selected_candidate_id')}` "
        f"| {_value(result, 'decision')} "
        f"| {_format_number(result.get('new_score'))}/{_format_number(_nested(result, 'candidate_result', 'target_delta'))} "
        f"| {_format_number(result.get('holdout_score'))}/{_format_number(_nested(result, 'candidate_result', 'holdout_delta'))} "
        f"| {_format_number(result.get('regression_score'))}/{_format_number(_nested(result, 'candidate_result', 'regression_delta'))} "
        f"| `{_value(result, 'active_checkpoint_id')}` "
        f"| {_value(result, 'rollback_performed')} "
        f"| {_value(_candidate_result(result), 'reject_reason')} |"
    )


def _accepted_lines(results: list[dict[str, Any]]) -> list[str]:
    accepted = [result for result in results if result.get("decision") == "accept"]
    if not accepted:
        return ["No accepted updates recorded."]
    return [
        f"- `{_value(result, 'run_id')}` accepted `{_value(result, 'selected_candidate_id')}` "
        f"from `{_value(result, 'starting_checkpoint_id')}` -> `{_value(result, 'active_checkpoint_id')}`."
        for result in accepted
    ]


def _rejected_lines(results: list[dict[str, Any]]) -> list[str]:
    rejected = [result for result in results if result.get("decision") == "reject"]
    if not rejected:
        return ["No rejected updates recorded."]
    return [
        f"- `{_value(result, 'run_id')}` rejected `{_value(result, 'candidate_checkpoint_id')}` "
        f"because {_value(_candidate_result(result), 'reject_reason')}; active stayed `{_value(result, 'active_checkpoint_id')}`."
        for result in rejected
    ]


def _candidate_budget_lines(results: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for result in results:
        summaries = result.get("candidate_summaries")
        if not isinstance(summaries, list):
            continue
        for summary in summaries:
            if not isinstance(summary, dict):
                continue
            lines.append(
                f"| `{_value(result, 'run_id')}` "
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
                f"| {summary.get('decision', 'unknown')} "
                f"| {summary.get('reject_reason', '') or ''} "
                f"| `{summary.get('active_checkpoint_after_decision', 'unknown')}` |"
            )
    return lines or ["| unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown |"]


def _lineage_lines(results: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for result in results:
        start = _value(result, "starting_checkpoint_id")
        final = _value(result, "active_checkpoint_id")
        selected = _value(result, "selected_candidate_id")
        if result.get("decision") == "accept":
            lines.append(f"- `{start}` -> `{selected}` -> active `{final}`.")
        else:
            lines.append(f"- `{start}` -> rejected candidate -> active `{final}`.")
    return lines or ["No checkpoint lineage recorded."]


def _trend_line(index: int, result: dict[str, Any]) -> str:
    return (
        f"| {index} "
        f"| `{_value(result, 'run_id')}` "
        f"| {_format_number(result.get('new_score'))} "
        f"| {_format_number(result.get('holdout_score'))} "
        f"| {_format_number(result.get('regression_score'))} "
        f"| {_format_number(_nested(result, 'candidate_result', 'target_delta'))} "
        f"| {_format_number(_nested(result, 'candidate_result', 'holdout_delta'))} "
        f"| {_format_number(_nested(result, 'candidate_result', 'regression_delta'))} |"
    )


def _sort_key(result: dict[str, Any]) -> tuple[str, str]:
    timestamp = _extract_timestamp(result)
    return (timestamp.isoformat() if timestamp else "", str(result.get("run_id", "")))


def _extract_timestamp(result: dict[str, Any]) -> datetime | None:
    for value in (result.get("timestamp"), result.get("created_at"), _nested(result, "candidate", "created_at")):
        if not value:
            continue
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            continue
    return None


def _timestamp_text(result: dict[str, Any]) -> str:
    timestamp = _extract_timestamp(result)
    return timestamp.isoformat() if timestamp else "unknown"


def _candidate_result(result: dict[str, Any]) -> dict[str, Any]:
    value = result.get("candidate_result", {})
    return value if isinstance(value, dict) else {}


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
    parser = argparse.ArgumentParser(description="Generate a Markdown history report for Phase 1 runs.")
    parser.add_argument("--results-glob", required=True, help="Glob matching Phase 1 result JSON files.")
    parser.add_argument("--out", required=True, help="Markdown output path.")
    args = parser.parse_args()

    path = build_report(args.results_glob, args.out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
