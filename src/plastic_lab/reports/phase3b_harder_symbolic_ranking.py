from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_results(results_glob: str) -> list[dict[str, Any]]:
    return [json.loads(Path(path).read_text(encoding="utf-8")) for path in sorted(glob.glob(results_glob))]


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    phase3b_results = [
        result for result in results
        if str(result.get("run_id", "")).startswith("phase3b_")
        or str(result.get("benchmark_name", "")) == "phase3b_harder_symbolic"
    ]
    rows = [row for result in phase3b_results for row in _candidate_rows(result)]
    return {
        "run_count": len(phase3b_results),
        "candidate_count": len(rows),
        "candidate_recipe_summary": _candidate_recipe_summary(rows),
        "selected_candidate_per_run": _selected_candidate_per_run(rows),
        "advisor_top1_accuracy": _advisor_top1_accuracy(rows),
        "advisor_top3_contains_winner_rate": _advisor_topk_contains_winner_rate(rows, 3),
        "will_regress_accuracy": _prediction_accuracy(rows, "will_regress"),
        "will_be_accepted_accuracy": _prediction_accuracy(rows, "will_be_accepted"),
        "will_be_selected_accuracy": _prediction_accuracy(rows, "will_be_selected"),
        "recipe_delta_table": _recipe_delta_table(rows),
        "cost_time_by_recipe": _cost_time_by_recipe(rows),
        "timing_summary": _timing_summary(phase3b_results, rows),
        "advisor_rank_vs_actual_rank": _advisor_rank_vs_actual_rank(rows),
        "missed_winner_cases": _missed_winner_cases(rows),
        "why_advisor_missed_winner": _why_advisor_missed_winner(rows),
        "all_candidates_tie_cases": _all_candidates_tie_cases(rows),
    }


def generate_markdown(metrics: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Phase 3B Harder Symbolic Ranking Report",
            "",
            "Phase 3B makes candidate ranking harder while keeping the advisor observational. Phase 1 old-vs-new gates still decide acceptance, rejection, rollback, and selection.",
            "",
            "## Summary",
            "",
            f"- Runs: {metrics['run_count']}",
            f"- Candidate rows: {metrics['candidate_count']}",
            f"- Advisor top-1 accuracy: {_fmt(metrics['advisor_top1_accuracy'])}",
            f"- Advisor top-3 contains winner: {_fmt(metrics['advisor_top3_contains_winner_rate'])}",
            f"- `will_regress` accuracy: {_fmt(metrics['will_regress_accuracy'])}",
            f"- `will_be_accepted` accuracy: {_fmt(metrics['will_be_accepted_accuracy'])}",
            f"- `will_be_selected` accuracy: {_fmt(metrics['will_be_selected_accuracy'])}",
            "",
            "## Candidate Recipe Summary",
            "",
            _recipe_summary_table(metrics["candidate_recipe_summary"]),
            "",
            "## Selected Candidate Per Run",
            "",
            _selected_table(metrics["selected_candidate_per_run"]),
            "",
            "## Target/Holdout/Regression Deltas By Recipe",
            "",
            _delta_table(metrics["recipe_delta_table"]),
            "",
            "## Cost/Time By Recipe",
            "",
            _cost_table(metrics["cost_time_by_recipe"]),
            "",
            "## Timing Summary",
            "",
            _timing_markdown(metrics["timing_summary"]),
            "",
            "## Advisor Rank Vs Actual Rank",
            "",
            _rank_table(metrics["advisor_rank_vs_actual_rank"]),
            "",
            "## Missed Winner Cases",
            "",
            _missed_table(metrics["missed_winner_cases"]),
            "",
            "## Why advisor missed the winner",
            "",
            _why_missed_table(metrics["why_advisor_missed_winner"]),
            "",
            "## Cases Where All Candidates Tie",
            "",
            _tie_table(metrics["all_candidates_tie_cases"]),
            "",
        ]
    )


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
        selection = _dict(evaluation.get("selection"))
        candidate_id = str(candidate.get("id", candidate_result.get("candidate_id", "unknown")))
        regression_delta = _number(candidate_result.get("regression_delta"))
        rows.append(
            {
                "run_id": str(result.get("run_id", "unknown")),
                "candidate_id": candidate_id,
                "candidate_recipe": str(metadata.get("candidate_recipe", _recipe_from_id(candidate_id)) or _recipe_from_id(candidate_id)),
                "lora_rank": _number(metadata.get("lora_rank", metadata.get("rank"))),
                "lora_rank_bucket": str(metadata.get("lora_rank_bucket", "unknown")),
                "replay_examples_used": _number(metadata.get("replay_examples_used")),
                "replay_regression_family_coverage_ratio": _number(metadata.get("replay_regression_family_coverage_ratio")),
                "replay_quality_score_v0": _number(metadata.get("replay_quality_score_v0")),
                "learning_rate": _number(metadata.get("learning_rate")),
                "advisor_rank": _number(metadata.get("advisor_rank"), 999999),
                "advisor_risk_score": _number(metadata.get("advisor_risk_score")),
                "advisor_selection_score": _number(metadata.get("advisor_selection_score")),
                "predicted_will_regress": bool(metadata.get("predicted_will_regress", False)),
                "actual_will_regress": regression_delta < 0.0 or _regression_failure_count(evaluation) > 0,
                "predicted_will_be_accepted": bool(metadata.get("predicted_will_be_accepted", False)),
                "actual_will_be_accepted": bool(selection.get("eligible", candidate_result.get("accepted", False))),
                "predicted_will_be_selected": bool(metadata.get("predicted_will_be_selected", False)),
                "actual_will_be_selected": bool(selection.get("selected", False)),
                "actual_rank": _number(selection.get("selection_rank"), 999999),
                "target_delta": _number(candidate_result.get("target_delta")),
                "holdout_delta": _number(candidate_result.get("holdout_delta")),
                "regression_delta": regression_delta,
                "eligible": bool(selection.get("eligible", candidate_result.get("accepted", False))),
                "selected": bool(selection.get("selected", False)),
                "reject_reason": str(candidate_result.get("reject_reason", "")),
                "training_time": _number(metadata.get("training_time_seconds", metadata.get("train_runtime"))),
                "eval_time_seconds": _number(metadata.get("eval_time_seconds")),
                "adapter_size": _number(metadata.get("adapter_size_bytes")),
                "regression_failure_count": _regression_failure_count(evaluation),
            }
        )
    return rows


def _candidate_recipe_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = _group(rows, "candidate_recipe")
    return [
        {
            "candidate_recipe": recipe,
            "count": len(items),
            "eligible_count": sum(1 for item in items if item["eligible"]),
            "selected_count": sum(1 for item in items if item["selected"]),
            "regression_failure_count": sum(int(item["regression_failure_count"]) for item in items),
            "avg_advisor_rank": _avg(items, "advisor_rank"),
        }
        for recipe, items in sorted(grouped.items())
    ]


def _selected_candidate_per_run(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for run_id, items in sorted(_group(rows, "run_id").items()):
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


def _recipe_delta_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "candidate_recipe": recipe,
            "avg_target_delta": _avg(items, "target_delta"),
            "avg_holdout_delta": _avg(items, "holdout_delta"),
            "avg_regression_delta": _avg(items, "regression_delta"),
        }
        for recipe, items in sorted(_group(rows, "candidate_recipe").items())
    ]


def _cost_time_by_recipe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "candidate_recipe": recipe,
            "avg_training_time": _avg(items, "training_time"),
            "avg_eval_time": _avg(items, "eval_time_seconds"),
        }
        for recipe, items in sorted(_group(rows, "candidate_recipe").items())
    ]


def _advisor_rank_vs_actual_rank(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "run_id": row["run_id"],
            "candidate_id": row["candidate_id"],
            "candidate_recipe": row["candidate_recipe"],
            "advisor_rank": row["advisor_rank"],
            "actual_rank": row["actual_rank"] if row["actual_rank"] != 999999 else None,
            "selected": row["selected"],
            "eligible": row["eligible"],
        }
        for row in sorted(rows, key=lambda item: (item["run_id"], item["advisor_rank"], item["candidate_id"]))
    ]


def _missed_winner_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = []
    for run_id, items in sorted(_group(rows, "run_id").items()):
        selected = next((item for item in items if item["selected"]), None)
        top = min(items, key=lambda item: item["advisor_rank"]) if items else None
        if selected and top and selected["candidate_id"] != top["candidate_id"]:
            cases.append(
                {
                    "run_id": run_id,
                    "advisor_top_candidate_id": top["candidate_id"],
                    "selected_candidate_id": selected["candidate_id"],
                    "selected_advisor_rank": selected["advisor_rank"],
                }
            )
    return cases


def _why_advisor_missed_winner(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = []
    for run_id, items in sorted(_group(rows, "run_id").items()):
        selected = next((item for item in items if item["selected"]), None)
        top = min(items, key=lambda item: item["advisor_rank"]) if items else None
        if selected and top and selected["candidate_id"] != top["candidate_id"]:
            cases.append(
                {
                    "run_id": run_id,
                    "advisor_top_candidate": _comparison_fields(top),
                    "selected_candidate": _comparison_fields(selected),
                    "diagnostic_labels": _diagnostic_labels(top, selected),
                }
            )
    return cases


def _comparison_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": row["candidate_id"],
        "candidate_recipe": row["candidate_recipe"],
        "lora_rank": row["lora_rank"],
        "lora_rank_bucket": row["lora_rank_bucket"],
        "replay_examples_used": row["replay_examples_used"],
        "replay_regression_family_coverage_ratio": row["replay_regression_family_coverage_ratio"],
        "replay_quality_score_v0": row["replay_quality_score_v0"],
        "learning_rate": row["learning_rate"],
        "target_delta": row["target_delta"],
        "holdout_delta": row["holdout_delta"],
        "regression_delta": row["regression_delta"],
        "eligible": row["eligible"],
        "reject_reason": row["reject_reason"],
        "advisor_rank": row["advisor_rank"],
        "advisor_selection_score": row["advisor_selection_score"],
        "advisor_risk_score": row["advisor_risk_score"],
    }


def _diagnostic_labels(top: dict[str, Any], selected: dict[str, Any]) -> list[str]:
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
    return labels


def _all_candidates_tie_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ties = []
    for run_id, items in sorted(_group(rows, "run_id").items()):
        triples = {
            (item["target_delta"], item["holdout_delta"], item["regression_delta"])
            for item in items
        }
        if len(items) > 1 and len(triples) == 1:
            ties.append({"run_id": run_id, "candidate_count": len(items), "shared_delta": list(next(iter(triples)))})
    return ties


def _timing_summary(results: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    slowest = max(
        rows,
        key=lambda row: _number(row.get("training_time")) + _number(row.get("eval_time_seconds")),
        default=None,
    )
    wall_clock_values = [
        _number_or_none(result.get("total_runtime_seconds"))
        for result in results
        if _number_or_none(result.get("total_runtime_seconds")) is not None
    ]
    total_training_time = sum(_number(row.get("training_time")) for row in rows)
    total_eval_time = sum(_number(row.get("eval_time_seconds")) for row in rows)
    return {
        "wall_clock_runtime": sum(wall_clock_values) if wall_clock_values else None,
        "total_training_time": total_training_time,
        "total_eval_time": total_eval_time,
        "total_measured_candidate_time": total_training_time + total_eval_time,
        "slowest_candidate": slowest.get("candidate_id") if isinstance(slowest, dict) else None,
        "total_adapter_checkpoint_size": sum(_number(row.get("adapter_size")) for row in rows),
        "training_time_by_candidate": {row["candidate_id"]: row.get("training_time", 0.0) for row in rows},
        "eval_time_by_candidate": {row["candidate_id"]: row.get("eval_time_seconds", 0.0) for row in rows},
    }


def _timing_markdown(timing: dict[str, Any]) -> str:
    lines = [
        f"- Wall-clock runtime: `{_format_optional_seconds(timing.get('wall_clock_runtime'))}`",
        f"- Total training time: `{_fmt(timing.get('total_training_time'))}` seconds",
        f"- Total eval time: `{_fmt(timing.get('total_eval_time'))}` seconds",
        f"- Total measured candidate time: `{_fmt(timing.get('total_measured_candidate_time'))}` seconds",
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


def _advisor_top1_accuracy(rows: list[dict[str, Any]]) -> float:
    return _advisor_topk_contains_winner_rate(rows, 1)


def _advisor_topk_contains_winner_rate(rows: list[dict[str, Any]], k: int) -> float:
    hits = 0
    total = 0
    for items in _group(rows, "run_id").values():
        selected = next((item for item in items if item["selected"]), None)
        if selected:
            total += 1
            top_ids = {item["candidate_id"] for item in sorted(items, key=lambda item: item["advisor_rank"])[:k]}
            hits += int(selected["candidate_id"] in top_ids)
    return hits / total if total else 0.0


def _prediction_accuracy(rows: list[dict[str, Any]], target: str) -> float:
    predicted = f"predicted_{target}"
    actual = f"actual_{target}"
    return sum(1 for row in rows if row[predicted] == row[actual]) / len(rows) if rows else 0.0


def _recipe_summary_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Recipe | Count | Eligible | Selected | Regression failures | Avg advisor rank |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| `{row['candidate_recipe']}` | {row['count']} | {row['eligible_count']} | {row['selected_count']} | {row['regression_failure_count']} | {_fmt(row['avg_advisor_rank'])} |")
    return "\n".join(lines)


def _selected_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Run ID | Selected candidate | Recipe | Advisor rank |", "|---|---|---|---:|"]
    for row in rows:
        lines.append(f"| `{row['run_id']}` | `{row['selected_candidate_id']}` | `{row['selected_candidate_recipe']}` | {row['advisor_rank'] or ''} |")
    return "\n".join(lines)


def _delta_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Recipe | Target delta | Holdout delta | Regression delta |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| `{row['candidate_recipe']}` | {_fmt(row['avg_target_delta'])} | {_fmt(row['avg_holdout_delta'])} | {_fmt(row['avg_regression_delta'])} |")
    return "\n".join(lines)


def _cost_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Recipe | Avg training time | Avg eval time |", "|---|---:|---:|"]
    for row in rows:
        lines.append(f"| `{row['candidate_recipe']}` | {_fmt(row['avg_training_time'])} | {_fmt(row['avg_eval_time'])} |")
    return "\n".join(lines)


def _rank_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Run ID | Candidate | Recipe | Advisor rank | Actual rank | Eligible | Selected |", "|---|---|---|---:|---:|---|---|"]
    for row in rows:
        lines.append(f"| `{row['run_id']}` | `{row['candidate_id']}` | `{row['candidate_recipe']}` | {_fmt(row['advisor_rank'])} | {row['actual_rank'] or ''} | {row['eligible']} | {row['selected']} |")
    return "\n".join(lines)


def _missed_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "- none"
    lines = ["| Run ID | Advisor top | Selected | Selected advisor rank |", "|---|---|---|---:|"]
    for row in rows:
        lines.append(f"| `{row['run_id']}` | `{row['advisor_top_candidate_id']}` | `{row['selected_candidate_id']}` | {_fmt(row['selected_advisor_rank'])} |")
    return "\n".join(lines)


def _why_missed_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "- none"
    lines = [
        "| Run ID | Advisor top recipe | Selected recipe | Top rank | Selected rank | Top replay | Selected replay | Top regression delta | Selected regression delta | Diagnostic labels |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        top = row["advisor_top_candidate"]
        selected = row["selected_candidate"]
        lines.append(
            f"| `{row['run_id']}` | `{top['candidate_recipe']}` | `{selected['candidate_recipe']}` | "
            f"{_fmt(top['advisor_rank'])} | {_fmt(selected['advisor_rank'])} | "
            f"{_fmt(top['replay_examples_used'])} | {_fmt(selected['replay_examples_used'])} | "
            f"{_fmt(top['regression_delta'])} | {_fmt(selected['regression_delta'])} | "
            f"`{', '.join(row['diagnostic_labels'])}` |"
        )
    return "\n".join(lines)


def _tie_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "- none"
    lines = ["| Run ID | Candidate count | Shared delta |", "|---|---:|---|"]
    for row in rows:
        lines.append(f"| `{row['run_id']}` | {row['candidate_count']} | `{row['shared_delta']}` |")
    return "\n".join(lines)


def _group(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key, "unknown"))].append(row)
    return grouped


def _regression_failure_count(evaluation: dict[str, Any]) -> int:
    return sum(1 for item in evaluation.get("eval_results", []) if isinstance(item, dict) and item.get("regression_failure"))


def _recipe_from_id(candidate_id: str) -> str:
    normalized = candidate_id.replace("-", "_")
    for recipe in [
        "naive_lora_medium_lr",
        "replay_lora_low_replay",
        "replay_lora_medium_replay",
        "replay_lora_high_replay",
        "replay_lora_high_lr",
        "rank4_lora",
    ]:
        if recipe in normalized:
            return recipe
    return "unknown"


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _number(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _number_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _avg(rows: list[dict[str, Any]], key: str) -> float:
    return sum(_number(row.get(key)) for row in rows) / len(rows) if rows else 0.0


def _fmt(value: object) -> str:
    return f"{_number(value):.3f}"


def _format_optional_seconds(value: object) -> str:
    number = _number_or_none(value)
    if number is None:
        return "not recorded"
    return f"{number:.3f} seconds"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 3B harder symbolic ranking report.")
    parser.add_argument("--results-glob", default="results/phase1/*.json")
    parser.add_argument("--out", default="reports/phase3b_harder_symbolic_ranking_report.md")
    parser.add_argument("--json-out", default="reports/phase3b_harder_symbolic_ranking_report.json")
    args = parser.parse_args()
    metrics = aggregate_results(load_results(args.results_glob))
    markdown_path, json_path = write_reports(metrics, args.out, args.json_out)
    print(f"phase3b harder symbolic ranking report wrote {markdown_path} and {json_path}")


if __name__ == "__main__":
    main()
