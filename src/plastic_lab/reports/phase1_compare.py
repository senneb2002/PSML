from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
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


def generate_compare_report(results: list[dict[str, Any]]) -> str:
    candidate_rows = _candidate_rows(results)
    grouped = _group_by_candidate(candidate_rows)
    run_rows = _run_rows(results)
    lines = [
        "# Phase 1 Candidate Comparison",
        "",
        "## Candidate Aggregates",
        "",
        "| Canonical candidate type | Candidate IDs seen | Run IDs seen | Runs | Eligible | Selected | Accepted rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Min target | Max target | Min holdout | Max holdout | Min regression | Max regression | Avg weighted score | Avg training time | Avg train loss | Avg trainable params | Avg adapter size | Timeouts | Reject reasons |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *[_aggregate_line(name, rows) for name, rows in sorted(grouped.items())],
        "",
        "## Runs",
        "",
        "| Run ID | Seed | Selected candidate | Decision | Target delta | Holdout delta | Regression delta | Active checkpoint |",
        "|---|---:|---|---|---:|---:|---:|---|",
        *[_run_line(row) for row in run_rows],
        "",
        "## Interpretation",
        "",
        *_interpretation_lines(grouped, results),
        "",
    ]
    return "\n".join(lines)


def build_report(results_glob: str, out_path: str | Path) -> Path:
    markdown = generate_compare_report(load_results(results_glob))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def _candidate_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        summaries = result.get("candidate_summaries")
        if isinstance(summaries, list) and summaries:
            for summary in summaries:
                if isinstance(summary, dict):
                    candidate_id = str(summary.get("candidate_id", summary.get("candidate_name", "unknown")))
                    rows.append(
                        {
                            **summary,
                            "run_id": result.get("run_id"),
                            "candidate_id": candidate_id,
                            "canonical_candidate_type": _canonical_candidate_type(summary, candidate_id),
                            "selected": summary.get("selected", candidate_id == result.get("selected_candidate_id")),
                        }
                    )
            continue
        rows.extend(_legacy_candidate_rows(result))
    return rows


def _legacy_candidate_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    evaluations = result.get("candidate_evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        candidate_result = _dict(result.get("candidate_result"))
        candidate_id = str(candidate_result.get("candidate_id", result.get("candidate_checkpoint_id", "unknown")))
        row = {
            "run_id": result.get("run_id"),
            "candidate_id": candidate_id,
            "candidate_name": candidate_id,
            "target_delta": candidate_result.get("target_delta"),
            "holdout_delta": candidate_result.get("holdout_delta"),
            "regression_delta": candidate_result.get("regression_delta"),
            "decision": result.get("decision", "unknown"),
            "reject_reason": candidate_result.get("reject_reason", ""),
            "active_checkpoint_after_decision": result.get("active_checkpoint_id"),
        }
        row["canonical_candidate_type"] = _canonical_candidate_type(row, candidate_id)
        return [
            row
        ]
    rows: list[dict[str, Any]] = []
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            continue
        candidate = _dict(evaluation.get("candidate"))
        metadata = _dict(candidate.get("metadata"))
        candidate_result = _dict(evaluation.get("candidate_result"))
        examples = candidate.get("training_examples", [])
        if not isinstance(examples, list):
            examples = []
        candidate_id = str(candidate.get("id", candidate_result.get("candidate_id", "unknown")))
        row = {
            "run_id": result.get("run_id"),
            "candidate_id": candidate_id,
            "candidate_name": candidate_id,
            "training_selection": "target_plus_replay" if _replay_count(examples) else "target_only",
            "train_examples_used": _train_count(examples),
            "replay_examples_used": _replay_count(examples),
            "optimizer_steps": metadata.get("optimizer_steps"),
            "train_runtime": metadata.get("train_runtime", metadata.get("training_time_seconds")),
            "train_loss": metadata.get("train_loss"),
            "trainable_params": metadata.get("trainable_parameter_count"),
            "adapter_size": metadata.get("adapter_size_bytes"),
            "target_delta": candidate_result.get("target_delta"),
            "holdout_delta": candidate_result.get("holdout_delta"),
            "regression_delta": candidate_result.get("regression_delta"),
            "decision": "accept" if candidate_result.get("accepted") is True else "reject",
            "reject_reason": candidate_result.get("reject_reason", ""),
            "timed_out": candidate_result.get("timed_out", metadata.get("timed_out", False)),
            "active_checkpoint_after_decision": result.get("active_checkpoint_id"),
        }
        row["canonical_candidate_type"] = _canonical_candidate_type(row, candidate_id)
        rows.append(row)
    return rows


def _group_by_candidate(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            str(row.get("canonical_candidate_type") or _canonical_candidate_type(row, str(row.get("candidate_id", ""))))
        ].append(row)
    return dict(grouped)


def _canonical_candidate_type(row: dict[str, Any], candidate_id: str) -> str:
    return _canonicalize_candidate_type(_candidate_type(row, candidate_id))


def _candidate_type(row: dict[str, Any], candidate_id: str) -> str:
    explicit_name = row.get("name")
    if explicit_name:
        return str(explicit_name)
    candidate_name = str(row.get("candidate_name", ""))
    if candidate_name and candidate_name != candidate_id and candidate_name not in {"unknown", "None"}:
        return candidate_name
    training_selection = row.get("training_selection")
    normalized = _normalized_candidate_suffix(candidate_id)
    if normalized:
        return normalized
    if training_selection:
        return str(training_selection)
    return candidate_id or "unknown"


def _canonicalize_candidate_type(candidate_type: str) -> str:
    aliases = {
        "target_only": "naive_lora",
        "target_plus_replay": "replay_lora",
        "target_with_replay": "replay_lora",
    }
    return aliases.get(candidate_type, candidate_type)


def _normalized_candidate_suffix(candidate_id: str) -> str | None:
    known = [
        "naive_lora",
        "replay_lora",
        "target_only",
        "target_with_replay",
        "exact_override",
        "noisy_pattern",
        "capacity_limited",
    ]
    for name in known:
        if candidate_id == name or candidate_id.endswith(f"-{name}") or candidate_id.endswith(f"_{name}"):
            return name
    return None


def _aggregate_line(candidate_type: str, rows: list[dict[str, Any]]) -> str:
    accepted = sum(1 for row in rows if _eligible(row))
    selected = sum(1 for row in rows if bool(row.get("selected", False)))
    reject_counts = Counter(
        reason
        for row in rows
        for reason in str(row.get("reject_reason", "")).split(";")
        if reason
    )
    candidate_ids_seen = _joined_unique(row.get("candidate_id", row.get("candidate_name")) for row in rows)
    run_ids_seen = _joined_unique(row.get("run_id") for row in rows)
    return (
        f"| `{candidate_type}` "
        f"| {candidate_ids_seen} "
        f"| {run_ids_seen} "
        f"| {len(rows)} "
        f"| {accepted} "
        f"| {selected} "
        f"| {_format_number(accepted / len(rows) if rows else None)} "
        f"| {_format_number(selected / len(rows) if rows else None)} "
        f"| {_format_number(_avg(rows, 'target_delta'))} "
        f"| {_format_number(_avg(rows, 'holdout_delta'))} "
        f"| {_format_number(_avg(rows, 'regression_delta'))} "
        f"| {_format_number(_min(rows, 'target_delta'))} "
        f"| {_format_number(_max(rows, 'target_delta'))} "
        f"| {_format_number(_min(rows, 'holdout_delta'))} "
        f"| {_format_number(_max(rows, 'holdout_delta'))} "
        f"| {_format_number(_min(rows, 'regression_delta'))} "
        f"| {_format_number(_max(rows, 'regression_delta'))} "
        f"| {_format_number(_avg(rows, 'weighted_score'))} "
        f"| {_format_number(_avg(rows, 'train_runtime'))} "
        f"| {_format_number(_avg(rows, 'train_loss'))} "
        f"| {_format_number(_avg(rows, 'trainable_params'))} "
        f"| {_format_number(_avg(rows, 'adapter_size'))} "
        f"| {sum(1 for row in rows if bool(row.get('timed_out', False)))} "
        f"| {_format_reject_counts(reject_counts)} |"
    )


def _run_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [
            {
                "run_id": result.get("run_id", "unknown"),
                "seed": _seed(result),
                "selected_candidate": result.get("selected_candidate_id") or "unknown",
                "decision": result.get("decision", "unknown"),
                "target_delta": _nested(result, "candidate_result", "target_delta"),
                "holdout_delta": _nested(result, "candidate_result", "holdout_delta"),
                "regression_delta": _nested(result, "candidate_result", "regression_delta"),
                "active_checkpoint": result.get("active_checkpoint_id", "unknown"),
            }
            for result in results
        ],
        key=lambda row: str(row["run_id"]),
    )


def _run_line(row: dict[str, Any]) -> str:
    return (
        f"| `{row.get('run_id', 'unknown')}` "
        f"| {_format_seed(row.get('seed'))} "
        f"| `{row.get('selected_candidate', 'unknown')}` "
        f"| {row.get('decision', 'unknown')} "
        f"| {_format_number(row.get('target_delta'))} "
        f"| {_format_number(row.get('holdout_delta'))} "
        f"| {_format_number(row.get('regression_delta'))} "
        f"| `{row.get('active_checkpoint', 'unknown')}` |"
    )


def _interpretation_lines(grouped: dict[str, list[dict[str, Any]]], results: list[dict[str, Any]]) -> list[str]:
    if not grouped:
        return ["No candidate data was available to compare."]
    safest = max(grouped.items(), key=lambda item: _avg_or(item[1], "regression_delta", float("-inf")))
    aggressive = max(grouped.items(), key=lambda item: _avg_or(item[1], "target_delta", float("-inf")))
    replay = grouped.get("replay_lora") or next((rows for name, rows in grouped.items() if "replay_lora" in name), [])
    non_replay = [
        row
        for name, rows in grouped.items()
        if "replay_lora" not in name
        for row in rows
    ]
    replay_preferred = bool(replay) and (
        (_accept_rate(replay) >= _accept_rate(non_replay))
        and ((_avg(replay, "regression_delta") or 0.0) >= (_avg(non_replay, "regression_delta") or 0.0))
    )
    tiny = _looks_tiny(results)
    return [
        f"- Safest candidate: `{safest[0]}` with average regression delta {_format_number(_avg(safest[1], 'regression_delta'))}.",
        f"- Most aggressive learner: `{aggressive[0]}` with average target delta {_format_number(_avg(aggressive[1], 'target_delta'))}.",
        f"- Replay LoRA is currently {'preferred' if replay_preferred else 'not clearly preferred'} based on acceptance rate and regression preservation.",
        f"- Data scale: {'tiny/demo data' if tiny else 'larger-than-demo result files'}; interpret trends accordingly.",
    ]


def _looks_tiny(results: list[dict[str, Any]]) -> bool:
    for result in results:
        summaries = result.get("candidate_summaries")
        if isinstance(summaries, list):
            for summary in summaries:
                if isinstance(summary, dict) and (_number(summary.get("train_examples_used")) or 0) > 8:
                    return False
    return True


def _seed(result: dict[str, Any]) -> Any:
    run = result.get("run")
    if isinstance(run, dict) and "seed" in run:
        return run["seed"]
    if "seed" in result:
        return result["seed"]
    if "run_seed" in result:
        return result["run_seed"]
    return "unknown (legacy result)"


def _train_count(examples: list[Any]) -> int:
    return sum(1 for row in examples if isinstance(row, dict) and row.get("split") == "train")


def _replay_count(examples: list[Any]) -> int:
    return sum(1 for row in examples if isinstance(row, dict) and row.get("split") == "regression")


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _nested(payload: dict[str, Any], *keys: str) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        number = _number(row.get(key))
        if number is not None:
            values.append(number)
    return values


def _avg(rows: list[dict[str, Any]], key: str) -> float | None:
    values = _values(rows, key)
    return sum(values) / len(values) if values else None


def _avg_or(rows: list[dict[str, Any]], key: str, fallback: float) -> float:
    value = _avg(rows, key)
    return fallback if value is None else value


def _min(rows: list[dict[str, Any]], key: str) -> float | None:
    values = _values(rows, key)
    return min(values) if values else None


def _max(rows: list[dict[str, Any]], key: str) -> float | None:
    values = _values(rows, key)
    return max(values) if values else None


def _accept_rate(rows: list[dict[str, Any]]) -> float:
    return sum(1 for row in rows if _eligible(row)) / len(rows) if rows else 0.0


def _eligible(row: dict[str, Any]) -> bool:
    if "eligible" in row:
        return bool(row["eligible"])
    return row.get("decision") == "accept"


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


def _format_seed(value: Any) -> str:
    number = _number(value)
    if number is None:
        return str(value)
    return f"{number:.3f}"


def _format_reject_counts(counter: Counter[str]) -> str:
    if not counter:
        return ""
    return ", ".join(f"{reason}={count}" for reason, count in sorted(counter.items()))


def _joined_unique(values: Any) -> str:
    unique = sorted({str(value) for value in values if value not in {None, "", "None"}})
    return ", ".join(f"`{value}`" for value in unique) if unique else "`unknown`"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an aggregate Phase 1 candidate comparison report.")
    parser.add_argument("--results-glob", required=True, help="Glob matching Phase 1 result JSON files.")
    parser.add_argument("--out", required=True, help="Markdown output path.")
    args = parser.parse_args()

    path = build_report(args.results_glob, args.out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
