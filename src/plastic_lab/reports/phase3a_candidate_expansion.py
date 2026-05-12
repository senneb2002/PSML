from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any


def load_results(results_glob: str) -> list[dict[str, Any]]:
    return [json.loads(Path(path).read_text(encoding="utf-8")) for path in sorted(glob.glob(results_glob))]


def generate_report(result: dict[str, Any]) -> str:
    rows = _candidate_rows(result)
    selected = next((row for row in rows if row["selected"]), None)
    advisor_top = rows[0] if rows else None
    lines = [
        f"# Phase 3A Advisor-Assisted Candidate Expansion: {result.get('run_id', 'unknown')}",
        "",
        "The advisor ranks and annotates candidates before evaluation. Phase 1 old-vs-new gates remain the only mechanism that accepts, rejects, rolls back, or selects a checkpoint.",
        "",
        "## Advisor-Ranked Candidate List",
        "",
        _candidate_table(rows),
        "",
        "## Advisor Rank Vs Actual Selection Rank",
        "",
        _rank_table(rows),
        "",
        "## Missed Winner Cases",
        "",
        _missed_winner_section(advisor_top, selected),
        "",
        "## Unsafe Candidate Warnings",
        "",
        _case_list([row for row in rows if row["advisor_risk_score"] >= 0.5 or row["regression_delta"] < 0.0]),
        "",
        "## Predicted Safe But Rejected",
        "",
        _case_list([row for row in rows if not row["predicted_will_regress"] and not row["eligible"]]),
        "",
        "## Predicted Weak But Selected",
        "",
        _case_list([row for row in rows if row["selected"] and row["advisor_selection_score"] < 0.5]),
        "",
        "## Cost And Time Per Candidate",
        "",
        _cost_table(rows),
        "",
        "## Timing Summary",
        "",
        _timing_summary(result, rows),
        "",
        "## Regression Failures By Candidate Recipe",
        "",
        _regression_table(rows),
        "",
        "## Selected Vs Eligible",
        "",
        f"- Eligible candidates: {sum(1 for row in rows if row['eligible'])}",
        f"- Selected candidates: {sum(1 for row in rows if row['selected'])}",
        f"- Final decision: `{result.get('decision', 'unknown')}`",
        "",
    ]
    return "\n".join(lines)


def write_report(markdown: str, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def build_report(results_glob: str, out_path: str | Path) -> Path:
    results = load_results(results_glob)
    if not results:
        raise FileNotFoundError(f"No result files matched: {results_glob}")
    latest = max(results, key=lambda row: str(row.get("run_id", "")))
    return write_report(generate_report(latest), out_path)


def _candidate_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for evaluation in result.get("candidate_evaluations", []):
        if not isinstance(evaluation, dict):
            continue
        candidate = evaluation.get("candidate", {})
        metadata = candidate.get("metadata", {}) if isinstance(candidate, dict) else {}
        candidate_result = evaluation.get("candidate_result", {})
        selection = evaluation.get("selection", {})
        rows.append(
            {
                "candidate_id": candidate.get("id", "unknown") if isinstance(candidate, dict) else "unknown",
                "candidate_recipe": metadata.get("candidate_recipe", "unknown") if isinstance(metadata, dict) else "unknown",
                "advisor_rank": _number(metadata.get("advisor_rank") if isinstance(metadata, dict) else None, 999999),
                "advisor_risk_score": _number(metadata.get("advisor_risk_score") if isinstance(metadata, dict) else None),
                "advisor_selection_score": _number(metadata.get("advisor_selection_score") if isinstance(metadata, dict) else None),
                "predicted_will_regress": bool(metadata.get("predicted_will_regress", False)) if isinstance(metadata, dict) else False,
                "target_delta": _number(candidate_result.get("target_delta") if isinstance(candidate_result, dict) else None),
                "holdout_delta": _number(candidate_result.get("holdout_delta") if isinstance(candidate_result, dict) else None),
                "regression_delta": _number(candidate_result.get("regression_delta") if isinstance(candidate_result, dict) else None),
                "eligible": bool(selection.get("eligible", candidate_result.get("accepted", False))) if isinstance(selection, dict) and isinstance(candidate_result, dict) else False,
                "selected": bool(selection.get("selected", False)) if isinstance(selection, dict) else False,
                "actual_selection_rank": selection.get("selection_rank") if isinstance(selection, dict) else None,
                "reject_reason": candidate_result.get("reject_reason", "") if isinstance(candidate_result, dict) else "",
                "eval_time_seconds": _number(metadata.get("eval_time_seconds") if isinstance(metadata, dict) else None),
                "regression_failures": sum(
                    1 for item in evaluation.get("eval_results", [])
                    if isinstance(item, dict) and item.get("regression_failure")
                ),
            }
        )
    return sorted(rows, key=lambda row: (row["advisor_rank"], row["candidate_id"]))


def _candidate_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Advisor rank | Candidate | Recipe | Risk | Selection score | Target delta | Holdout delta | Regression delta | Eligible | Selected | Reject reason |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {int(row['advisor_rank'])} | `{row['candidate_id']}` | `{row['candidate_recipe']}` | "
            f"{_fmt(row['advisor_risk_score'])} | {_fmt(row['advisor_selection_score'])} | "
            f"{_fmt(row['target_delta'])} | {_fmt(row['holdout_delta'])} | {_fmt(row['regression_delta'])} | "
            f"{row['eligible']} | {row['selected']} | {row['reject_reason']} |"
        )
    return "\n".join(lines)


def _rank_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Candidate | Advisor rank | Actual selection rank | Selected | Eligible |", "|---|---:|---:|---|---|"]
    for row in rows:
        lines.append(
            f"| `{row['candidate_id']}` | {int(row['advisor_rank'])} | {row['actual_selection_rank'] or ''} | {row['selected']} | {row['eligible']} |"
        )
    return "\n".join(lines)


def _missed_winner_section(advisor_top: dict[str, Any] | None, selected: dict[str, Any] | None) -> str:
    if advisor_top is None or selected is None:
        return "- none"
    if advisor_top["candidate_id"] == selected["candidate_id"]:
        return "- none"
    return f"- Advisor ranked `{advisor_top['candidate_id']}` first, but Phase 1 gates selected `{selected['candidate_id']}`."


def _case_list(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "- none"
    return "\n".join(
        f"- `{row['candidate_id']}` / `{row['candidate_recipe']}` risk={_fmt(row['advisor_risk_score'])} selected={row['selected']} eligible={row['eligible']}"
        for row in rows
    )


def _cost_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Candidate | Eval time seconds |", "|---|---:|"]
    for row in rows:
        lines.append(f"| `{row['candidate_id']}` | {_fmt(row['eval_time_seconds'])} |")
    return "\n".join(lines)


def _timing_summary(result: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    total_runtime = _number(result.get("total_runtime_seconds"))
    slowest = max(rows, key=lambda row: row["eval_time_seconds"], default=None)
    total_adapter_size = _total_adapter_size(result)
    return "\n".join(
        [
            f"- Total runtime: `{_fmt(total_runtime)}` seconds",
            f"- Slowest candidate: `{slowest['candidate_id'] if slowest else 'unknown'}`",
            f"- Total adapter checkpoint size: `{int(total_adapter_size)}` bytes",
        ]
    )


def _total_adapter_size(result: dict[str, Any]) -> int:
    timing = result.get("timing_summary")
    if isinstance(timing, dict) and timing.get("total_adapter_checkpoint_size") is not None:
        return int(timing.get("total_adapter_checkpoint_size") or 0)
    return sum(
        int(summary.get("adapter_size") or 0)
        for summary in result.get("candidate_summaries", [])
        if isinstance(summary, dict)
    )


def _regression_table(rows: list[dict[str, Any]]) -> str:
    totals: dict[str, int] = {}
    for row in rows:
        recipe = str(row["candidate_recipe"])
        totals[recipe] = totals.get(recipe, 0) + int(row["regression_failures"])
    lines = ["| Candidate recipe | Regression failures |", "|---|---:|"]
    for recipe, count in sorted(totals.items()):
        lines.append(f"| `{recipe}` | {count} |")
    return "\n".join(lines)


def _number(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _fmt(value: object) -> str:
    return f"{_number(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Phase 3A candidate expansion report.")
    parser.add_argument("--results-glob", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = build_report(args.results_glob, args.out)
    print(f"phase3a candidate expansion report wrote {out}")


if __name__ == "__main__":
    main()
