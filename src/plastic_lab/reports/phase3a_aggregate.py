from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_PRIMARY_RUN_IDS = ["phase3a_symbolic_1", "phase3a_symbolic_2", "phase3a_symbolic_3"]


def load_results(results_glob: str) -> list[dict[str, Any]]:
    results = []
    for path in sorted(glob.glob(results_glob)):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["_source_path"] = path
        results.append(payload)
    return results


def aggregate_results(
    results: list[dict[str, Any]],
    primary_run_ids: list[str] | None = None,
    include_retries: bool = False,
) -> dict[str, Any]:
    primary = set(primary_run_ids or DEFAULT_PRIMARY_RUN_IDS)
    selected_results = [result for result in results if str(result.get("run_id")) in primary]
    all_rows = [row for result in selected_results for row in _candidate_rows(result)]
    rows, retry_report = _dedupe_retry_rows(all_rows, include_retries=include_retries)
    runs = sorted({str(row["run_id"]) for row in rows})
    excluded = _runs_excluded_with_reason(primary, selected_results, rows)
    return {
        "primary_run_ids": sorted(primary),
        "included_run_ids": runs,
        "include_retries": include_retries,
        "candidate_count": len(rows),
        "primary_rows_used": retry_report["primary_rows_used"],
        "retry_rows_ignored": retry_report["retry_rows_ignored"],
        "retry_only_candidates_skipped": retry_report["retry_only_candidates_skipped"],
        "runs_excluded_with_reason": excluded,
        "duplicate_retry_rows_detected": retry_report["duplicate_retry_rows_detected"],
        "duplicate_retry_candidate_ids": retry_report["duplicate_retry_candidate_ids"],
        "warnings": retry_report["warnings"],
        "candidate_recipe_summary": _candidate_recipe_summary(rows),
        "selected_candidate_per_run": _selected_candidate_per_run(rows),
        "advisor_top1_accuracy": _advisor_top1_accuracy(rows),
        "advisor_top3_contains_winner_rate": _advisor_topk_contains_winner_rate(rows, 3),
        "will_regress_accuracy": _prediction_accuracy(rows, "will_regress"),
        "will_be_accepted_accuracy": _prediction_accuracy(rows, "will_be_accepted"),
        "will_be_selected_accuracy": _prediction_accuracy(rows, "will_be_selected"),
        "naive_vs_replay_regression_deltas": _naive_vs_replay_regression_deltas(rows),
        "eligible_count": sum(1 for row in rows if row["eligible"]),
        "selected_count": sum(1 for row in rows if row["selected"]),
        "unsafe_candidate_warning_count": sum(1 for row in rows if _unsafe(row)),
        "missed_winner_cases": _missed_winner_cases(rows),
        "timing_summary": _timing_summary(selected_results, rows),
    }


def generate_markdown(metrics: dict[str, Any]) -> str:
    lines = [
        "# Phase 3A Aggregate Report",
        "",
        "## Scope",
        "",
        f"- Primary run IDs: {', '.join(f'`{run_id}`' for run_id in metrics['primary_run_ids'])}",
        f"- Included run IDs: {', '.join(f'`{run_id}`' for run_id in metrics['included_run_ids']) or 'none'}",
        f"- Include retries: `{metrics['include_retries']}`",
        f"- Candidate rows: {metrics['candidate_count']}",
        f"- Primary rows used: {metrics['primary_rows_used']}",
        f"- Retry rows ignored: {metrics['retry_rows_ignored']}",
        f"- Retry-only candidates skipped: {metrics['retry_only_candidates_skipped']}",
        f"- Duplicate/retry rows detected: {metrics['duplicate_retry_rows_detected']}",
        "- Phase 3A status: `provisional complete`",
        "- Known issue: `phase3a_symbolic_1` had retry-only rows and was excluded from the clean aggregate.",
        "- Clean aggregate basis: `phase3a_symbolic_2` and `phase3a_symbolic_3` only.",
        *_warning_lines(metrics.get("warnings", [])),
        "",
        "## Candidate Recipe Summary",
        "",
        _recipe_table(metrics["candidate_recipe_summary"]),
        "",
        "## Selected Candidate Per Run",
        "",
        _selected_table(metrics["selected_candidate_per_run"]),
        "",
        "## Advisor Metrics",
        "",
        f"- Advisor top-1 accuracy: {_fmt(metrics['advisor_top1_accuracy'])}",
        f"- Advisor top-3 contains winner rate: {_fmt(metrics['advisor_top3_contains_winner_rate'])}",
        f"- `will_regress` accuracy: {_fmt(metrics['will_regress_accuracy'])}",
        f"- `will_be_accepted` accuracy: {_fmt(metrics['will_be_accepted_accuracy'])}",
        f"- `will_be_selected` accuracy: {_fmt(metrics['will_be_selected_accuracy'])}",
        "",
        "## Naive Vs Replay Regression Deltas",
        "",
        _type_delta_table(metrics["naive_vs_replay_regression_deltas"]),
        "",
        "## Timing Summary",
        "",
        _timing_summary_markdown(metrics["timing_summary"]),
        "",
        "## Eligible Vs Selected",
        "",
        f"- Eligible candidates: {metrics['eligible_count']}",
        f"- Selected candidates: {metrics['selected_count']}",
        "",
        "## Unsafe Candidate Warnings",
        "",
        f"- Unsafe candidate warning count: {metrics['unsafe_candidate_warning_count']}",
        "",
        "## Missed Winner Cases",
        "",
        _missed_winner_table(metrics["missed_winner_cases"]),
        "",
        "## Duplicate/Retry Rows",
        "",
        _retry_list(metrics["duplicate_retry_candidate_ids"]),
        "",
        "## Runs Excluded With Reason",
        "",
        _excluded_runs_table(metrics.get("runs_excluded_with_reason", [])),
        "",
    ]
    return "\n".join(lines)


def write_reports(metrics: dict[str, Any], markdown_out: str | Path, json_out: str | Path) -> tuple[Path, Path]:
    markdown_path = Path(markdown_out)
    json_path = Path(json_out)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(generate_markdown(metrics), encoding="utf-8")
    json_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return markdown_path, json_path


def _candidate_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for evaluation in result.get("candidate_evaluations", []):
        if not isinstance(evaluation, dict):
            continue
        candidate = _dict(evaluation.get("candidate"))
        metadata = _dict(candidate.get("metadata"))
        candidate_result = _dict(evaluation.get("candidate_result"))
        candidate_id = str(candidate.get("id", candidate_result.get("candidate_id", "unknown")))
        selection = _dict(evaluation.get("selection"))
        summary = _summary_for_candidate(result, candidate_id)
        regression_delta = _number(candidate_result.get("regression_delta"))
        eligible = bool(selection.get("eligible", candidate_result.get("accepted", False)))
        selected = bool(selection.get("selected", False))
        rows.append(
            {
                "run_id": str(result.get("run_id", "unknown")),
                "seed": result.get("seed", _dict(result.get("run")).get("seed")),
                "candidate_id": candidate_id,
                "candidate_recipe": str(metadata.get("candidate_recipe", _recipe_from_id(candidate_id)) or _recipe_from_id(candidate_id)),
                "canonical_candidate_type": str(metadata.get("canonical_candidate_type", _canonical_type(candidate_id)) or _canonical_type(candidate_id)),
                "advisor_rank": _number(metadata.get("advisor_rank"), 999999),
                "advisor_risk_score": _number(metadata.get("advisor_risk_score")),
                "advisor_selection_score": _number(metadata.get("advisor_selection_score")),
                "predicted_will_regress": bool(metadata.get("predicted_will_regress", False)),
                "actual_will_regress": regression_delta < 0.0 or _regression_failure_count(evaluation) > 0,
                "predicted_will_be_accepted": bool(metadata.get("predicted_will_be_accepted", False)),
                "actual_will_be_accepted": eligible,
                "predicted_will_be_selected": bool(metadata.get("predicted_will_be_selected", False)),
                "actual_will_be_selected": selected,
                "target_delta": _number(candidate_result.get("target_delta")),
                "holdout_delta": _number(candidate_result.get("holdout_delta")),
                "regression_delta": regression_delta,
                "eligible": eligible,
                "selected": selected,
                "reject_reason": str(candidate_result.get("reject_reason", "")),
                "regression_failure_count": _regression_failure_count(evaluation),
                "training_time": _number(metadata.get("training_time_seconds", metadata.get("train_runtime", summary.get("train_runtime")))),
                "eval_time": _number(metadata.get("eval_time_seconds")),
                "adapter_size": _number(metadata.get("adapter_size_bytes", summary.get("adapter_size"))),
            }
        )
    return rows


def _dedupe_retry_rows(rows: list[dict[str, Any]], include_retries: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["run_id"]), str(row["candidate_recipe"]), str(row.get("seed", "unknown")))].append(row)

    used: list[dict[str, Any]] = []
    retry_rows_ignored: list[dict[str, Any]] = []
    retry_only_skipped: list[dict[str, Any]] = []
    warnings: list[str] = []
    for key, items in sorted(grouped.items()):
        clean = [row for row in items if not _is_retry(row["candidate_id"])]
        retries = [row for row in items if _is_retry(row["candidate_id"])]
        if clean:
            used.append(_preferred_clean_row(clean))
            retry_rows_ignored.extend(retries)
            if retries:
                warnings.append(
                    f"retry rows ignored for run={key[0]} recipe={key[1]} because clean primary row is available"
                )
            continue
        if retries and include_retries:
            used.append(_latest_retry(retries))
            retry_rows_ignored.extend(row for row in retries if row is not used[-1])
            continue
        retry_only_skipped.extend(retries)

    return used, {
        "primary_rows_used": sum(1 for row in used if not _is_retry(row["candidate_id"])),
        "retry_rows_ignored": len(retry_rows_ignored),
        "retry_only_candidates_skipped": len(retry_only_skipped),
        "duplicate_retry_rows_detected": sum(1 for row in rows if _is_retry(row["candidate_id"])),
        "duplicate_retry_candidate_ids": sorted(row["candidate_id"] for row in rows if _is_retry(row["candidate_id"])),
        "warnings": warnings,
    }


def _preferred_clean_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return sorted(rows, key=lambda row: row["candidate_id"])[0]


def _latest_retry(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(rows, key=lambda row: (_attempt_number(row["candidate_id"]), row["candidate_id"]))


def _attempt_number(candidate_id: str) -> int:
    marker = "-attempt-"
    if marker not in candidate_id:
        return 1
    try:
        return int(candidate_id.rsplit(marker, 1)[1])
    except ValueError:
        return 1


def _runs_excluded_with_reason(
    primary_run_ids: set[str],
    selected_results: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> list[dict[str, str]]:
    result_ids = {str(result.get("run_id", "unknown")) for result in selected_results}
    included_ids = {str(row["run_id"]) for row in rows}
    excluded = []
    for run_id in sorted(primary_run_ids):
        if run_id not in result_ids:
            excluded.append({"run_id": run_id, "reason": "result_file_missing"})
        elif run_id not in included_ids:
            excluded.append({"run_id": run_id, "reason": "no_clean_primary_candidate_rows"})
    return excluded


def _candidate_recipe_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["candidate_recipe"]].append(row)
    return [
        {
            "candidate_recipe": recipe,
            "count": len(items),
            "eligible_count": sum(1 for item in items if item["eligible"]),
            "selected_count": sum(1 for item in items if item["selected"]),
            "average_target_delta": _avg(items, "target_delta"),
            "average_holdout_delta": _avg(items, "holdout_delta"),
            "average_regression_delta": _avg(items, "regression_delta"),
            "unsafe_warning_count": sum(1 for item in items if _unsafe(item)),
            "reject_reason_counts": dict(Counter(item["reject_reason"] for item in items if item["reject_reason"])),
        }
        for recipe, items in sorted(grouped.items())
    ]


def _selected_candidate_per_run(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = _rows_by_run(rows)
    table = []
    for run_id, items in sorted(grouped.items()):
        selected = next((item for item in items if item["selected"]), None)
        table.append(
            {
                "run_id": run_id,
                "selected_candidate_id": selected["candidate_id"] if selected else None,
                "selected_candidate_recipe": selected["candidate_recipe"] if selected else None,
                "advisor_rank": selected["advisor_rank"] if selected else None,
            }
        )
    return table


def _advisor_top1_accuracy(rows: list[dict[str, Any]]) -> float:
    grouped = _rows_by_run(rows)
    hits = 0
    total = 0
    for items in grouped.values():
        selected = next((item for item in items if item["selected"]), None)
        top = min(items, key=lambda item: item["advisor_rank"]) if items else None
        if selected and top:
            total += 1
            hits += int(selected["candidate_id"] == top["candidate_id"])
    return hits / total if total else 0.0


def _advisor_topk_contains_winner_rate(rows: list[dict[str, Any]], k: int) -> float:
    grouped = _rows_by_run(rows)
    hits = 0
    total = 0
    for items in grouped.values():
        selected = next((item for item in items if item["selected"]), None)
        if selected:
            total += 1
            top_ids = {item["candidate_id"] for item in sorted(items, key=lambda row: row["advisor_rank"])[:k]}
            hits += int(selected["candidate_id"] in top_ids)
    return hits / total if total else 0.0


def _prediction_accuracy(rows: list[dict[str, Any]], target: str) -> float:
    predicted_key = f"predicted_{target}"
    actual_key = f"actual_{target}"
    items = [row for row in rows if predicted_key in row and actual_key in row]
    if not items:
        return 0.0
    return sum(1 for row in items if bool(row[predicted_key]) == bool(row[actual_key])) / len(items)


def _naive_vs_replay_regression_deltas(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = "naive_lora" if row["canonical_candidate_type"].startswith("naive") else "replay_lora"
        grouped[key].append(row)
    return [
        {
            "canonical_candidate_type": key,
            "count": len(items),
            "average_regression_delta": _avg(items, "regression_delta"),
            "min_regression_delta": min((item["regression_delta"] for item in items), default=0.0),
            "max_regression_delta": max((item["regression_delta"] for item in items), default=0.0),
        }
        for key, items in sorted(grouped.items())
    ]


def _missed_winner_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = []
    for run_id, items in sorted(_rows_by_run(rows).items()):
        selected = next((item for item in items if item["selected"]), None)
        top = min(items, key=lambda item: item["advisor_rank"]) if items else None
        if selected and top and selected["candidate_id"] != top["candidate_id"]:
            cases.append(
                {
                    "run_id": run_id,
                    "advisor_top_candidate_id": top["candidate_id"],
                    "advisor_top_recipe": top["candidate_recipe"],
                    "selected_candidate_id": selected["candidate_id"],
                    "selected_recipe": selected["candidate_recipe"],
                    "selected_advisor_rank": selected["advisor_rank"],
                }
            )
    return cases


def _recipe_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Candidate recipe | Count | Eligible | Selected | Avg target delta | Avg holdout delta | Avg regression delta | Unsafe warnings | Reject reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        reasons = ", ".join(f"{key}={value}" for key, value in row["reject_reason_counts"].items())
        lines.append(
            f"| `{row['candidate_recipe']}` | {row['count']} | {row['eligible_count']} | {row['selected_count']} | "
            f"{_fmt(row['average_target_delta'])} | {_fmt(row['average_holdout_delta'])} | "
            f"{_fmt(row['average_regression_delta'])} | {row['unsafe_warning_count']} | {reasons} |"
        )
    return "\n".join(lines)


def _selected_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Run ID | Selected candidate | Recipe | Advisor rank |", "|---|---|---|---:|"]
    for row in rows:
        lines.append(
            f"| `{row['run_id']}` | `{row['selected_candidate_id']}` | `{row['selected_candidate_recipe']}` | {row['advisor_rank'] or ''} |"
        )
    return "\n".join(lines)


def _type_delta_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Candidate type | Count | Avg regression delta | Min | Max |", "|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| `{row['canonical_candidate_type']}` | {row['count']} | {_fmt(row['average_regression_delta'])} | "
            f"{_fmt(row['min_regression_delta'])} | {_fmt(row['max_regression_delta'])} |"
        )
    return "\n".join(lines)


def _missed_winner_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "- none"
    lines = ["| Run ID | Advisor top | Top recipe | Selected | Selected recipe | Selected advisor rank |", "|---|---|---|---|---|---:|"]
    for row in rows:
        lines.append(
            f"| `{row['run_id']}` | `{row['advisor_top_candidate_id']}` | `{row['advisor_top_recipe']}` | "
            f"`{row['selected_candidate_id']}` | `{row['selected_recipe']}` | {row['selected_advisor_rank']} |"
        )
    return "\n".join(lines)


def _retry_list(candidate_ids: list[str]) -> str:
    if not candidate_ids:
        return "- none"
    return "\n".join(f"- `{candidate_id}`" for candidate_id in candidate_ids)


def _timing_summary(results: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_runtime = sum(_number(result.get("total_runtime_seconds")) for result in results)
    slowest = max(
        rows,
        key=lambda row: _number(row.get("training_time")) + _number(row.get("eval_time")),
        default=None,
    )
    grouped = _group_by_recipe(rows)
    return {
        "total_runtime": total_runtime,
        "slowest_candidate": slowest.get("candidate_id") if isinstance(slowest, dict) else None,
        "total_adapter_checkpoint_size": sum(_number(row.get("adapter_size")) for row in rows),
        "training_time_by_candidate": {row["candidate_id"]: row.get("training_time", 0.0) for row in rows},
        "eval_time_by_candidate": {row["candidate_id"]: row.get("eval_time", 0.0) for row in rows},
        "training_time_by_recipe": {
            recipe: _avg(items, "training_time") for recipe, items in sorted(grouped.items())
        },
    }


def _timing_summary_markdown(timing: dict[str, Any]) -> str:
    lines = [
        f"- Total runtime: `{_fmt(timing.get('total_runtime'))}` seconds",
        f"- Slowest candidate: `{timing.get('slowest_candidate', 'unknown')}`",
        f"- Total adapter checkpoint size: `{int(_number(timing.get('total_adapter_checkpoint_size')))}` bytes",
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
        lines.append(f"| `{candidate}` | {_fmt(training.get(candidate))} | {_fmt(evals.get(candidate))} |")
    return "\n".join(lines)


def _summary_for_candidate(result: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    for summary in result.get("candidate_summaries", []):
        if isinstance(summary, dict) and str(summary.get("candidate_name")) == candidate_id:
            return summary
    return {}


def _group_by_recipe(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("candidate_recipe", "unknown"))].append(row)
    return grouped


def _warning_lines(warnings: list[str]) -> list[str]:
    return [f"- Warning: {warning}" for warning in warnings]


def _excluded_runs_table(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "- none"
    lines = ["| Run ID | Reason |", "|---|---|"]
    for row in rows:
        lines.append(f"| `{row['run_id']}` | `{row['reason']}` |")
    return "\n".join(lines)


def _rows_by_run(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["run_id"]].append(row)
    return grouped


def _unsafe(row: dict[str, Any]) -> bool:
    return row["advisor_risk_score"] >= 0.5 or row["actual_will_regress"]


def _is_retry(candidate_id: str) -> bool:
    return "-attempt-" in candidate_id


def _regression_failure_count(evaluation: dict[str, Any]) -> int:
    return sum(
        1 for item in evaluation.get("eval_results", [])
        if isinstance(item, dict) and item.get("regression_failure")
    )


def _recipe_from_id(candidate_id: str) -> str:
    normalized = candidate_id.replace("-", "_")
    recipes = [
        "synthetic_replay_lora_stub",
        "naive_lora_medium_lr",
        "naive_lora_low_lr",
        "naive_lora_high_lr",
        "replay_lora_medium_replay",
        "replay_lora_low_replay",
        "replay_lora_high_replay",
        "replay_lora_low_lr",
        "replay_lora_high_lr",
        "rank2_lora",
        "rank4_lora",
        "naive_lora",
        "replay_lora",
    ]
    for recipe in recipes:
        if recipe in normalized:
            return recipe
    return "unknown"


def _canonical_type(candidate_id: str) -> str:
    recipe = _recipe_from_id(candidate_id)
    if recipe.startswith("naive"):
        return "naive_lora"
    if recipe.startswith("replay") or recipe.startswith("rank") or recipe.startswith("synthetic"):
        return "replay_lora"
    return "unknown"


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _number(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _avg(rows: list[dict[str, Any]], key: str) -> float:
    return sum(_number(row.get(key)) for row in rows) / len(rows) if rows else 0.0


def _fmt(value: object) -> str:
    return f"{_number(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an aggregate Phase 3A candidate expansion report.")
    parser.add_argument("--results-glob", default="results/phase1/*.json")
    parser.add_argument("--out", default="reports/phase3a_aggregate_report.md")
    parser.add_argument("--json-out", default="reports/phase3a_aggregate_report.json")
    parser.add_argument("--include-retries", action="store_true")
    parser.add_argument("--run-id", action="append", dest="run_ids", help="Primary run id to include; repeatable.")
    args = parser.parse_args()

    metrics = aggregate_results(
        load_results(args.results_glob),
        primary_run_ids=args.run_ids or DEFAULT_PRIMARY_RUN_IDS,
        include_retries=args.include_retries,
    )
    markdown_path, json_path = write_reports(metrics, args.out, args.json_out)
    print(f"phase3a aggregate report wrote {markdown_path} and {json_path}")


if __name__ == "__main__":
    main()
