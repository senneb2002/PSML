from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from plastic_lab.phase2.advisor_report import (
    TARGETS,
    apply_report_filters,
    normalize_advisor_rows,
    split_real_fixture_rows,
)
from plastic_lab.phase2.dataset import Outcome, load_outcomes


def find_disagreements(rows: list[Outcome]) -> list[dict[str, Any]]:
    disagreements: list[dict[str, Any]] = []
    for row in normalize_advisor_rows(rows):
        for target in TARGETS:
            predicted_key = f"predicted_{target}"
            actual_key = f"actual_{target}"
            if predicted_key not in row or actual_key not in row:
                continue
            predicted = bool(row.get(predicted_key))
            actual = bool(row.get(actual_key))
            if predicted == actual:
                continue
            kind = "false_positive" if predicted and not actual else "false_negative"
            disagreements.append(
                {
                    "target": target,
                    "kind": kind,
                    "row": row,
                    "explanation": likely_explanation(row, target, kind),
                    "recommendations": feature_recommendations(row, target, kind),
                }
            )
    return disagreements


def disagreement_counts(disagreements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str]] = Counter(
        (str(item["target"]), str(item["kind"])) for item in disagreements
    )
    table = []
    for target in TARGETS:
        table.append(
            {
                "target": target,
                "false_positives": counts[(target, "false_positive")],
                "false_negatives": counts[(target, "false_negative")],
            }
        )
    return table


def generate_report(
    rows: list[Outcome],
    exclude_run_id_prefix: str = "advisor-test",
    benchmark_filter: str | None = None,
    real_runs_only: bool = True,
) -> str:
    normalized_rows = normalize_advisor_rows(rows)
    predicted_rows = [row for row in normalized_rows if row.get("predictor_name")]
    real_rows, fixture_rows = split_real_fixture_rows(predicted_rows, exclude_run_id_prefix)
    primary_rows = real_rows if real_runs_only else predicted_rows
    filtered_rows = apply_report_filters(
        primary_rows,
        exclude_run_id_prefix=exclude_run_id_prefix if real_runs_only else "",
        benchmark_filter=benchmark_filter,
    )
    disagreements = find_disagreements(filtered_rows)
    fixture_disagreements = find_disagreements(fixture_rows)
    lines = [
        "# Phase 2E Advisor Disagreements",
        "",
        "This report inspects where the Phase 2 advisor disagreed with observed Phase 1 outcomes. The advisor remains observational only; Phase 1 gates still decide acceptance, selection, and rollback.",
        "",
        "## Summary",
        "",
        f"- Outcome rows: {len(rows)}",
        f"- Rows with advisor predictions: {len(predicted_rows)}",
        f"- Rows in primary analysis: {len(filtered_rows)}",
        f"- Test/fixture rows separated: {len(fixture_rows)}",
        f"- Disagreements in primary analysis: {len(disagreements)}",
        f"- Fixture disagreements separated: {len(fixture_disagreements)}",
        f"- Excluded run ID prefix: `{exclude_run_id_prefix}`" if exclude_run_id_prefix else "- Excluded run ID prefix: none",
        f"- Benchmark filter: `{benchmark_filter}`" if benchmark_filter else "- Benchmark filter: none",
        f"- Real runs only: {real_runs_only}",
        "",
        "## Disagreement Counts",
        "",
        _counts_table(disagreements),
        "",
        "## False Positives And False Negatives By Target",
        "",
        *_target_sections(disagreements),
        "",
        "## Feature Addition Recommendations",
        "",
        _recommendation_summary(disagreements),
        "",
        "## Test/Fixture Disagreements",
        "",
        _fixture_summary(fixture_disagreements),
        "",
    ]
    return "\n".join(lines)


def write_report(markdown: str, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def likely_explanation(row: Outcome, target: str, kind: str) -> str:
    recipe = str(row.get("candidate_recipe", "unknown"))
    benchmark = str(row.get("benchmark_name", "unknown"))
    replay_used = _int(row.get("replay_examples_used"))
    learning_rate_bucket = str(row.get("learning_rate_bucket", "unknown"))
    rank_bucket = str(row.get("lora_rank_bucket", "unknown"))

    if target == "will_regress" and kind == "false_negative":
        if recipe.startswith("replay_lora") and replay_used <= 2:
            return "The advisor trusted replay, but the replay set was probably too small to cover conflicting regression families."
        if learning_rate_bucket == "high" or "high_lr" in recipe:
            return "High learning rate can override replay protection; the advisor likely missed a learning-rate by replay interaction."
        if recipe.startswith("naive_lora"):
            return "The advisor underestimated target-only over-application on near-conflicting regression tasks."
    if target == "will_regress" and kind == "false_positive":
        if recipe.startswith("naive_lora") and learning_rate_bucket in {"low", "very_low"}:
            return "The advisor treated naive LoRA as risky, but the low learning rate made the update conservative."
        if recipe.startswith("replay_lora") and replay_used >= 4:
            return "The advisor warned about regression despite enough replay coverage for this benchmark."
    if target in {"will_be_accepted", "will_be_selected"} and kind == "false_negative":
        if target == "will_be_selected" and int(float(row.get("candidate_count_in_run") or 0)) > 1:
            return "The advisor missed candidate-set context: this candidate beat competing recipes despite coarse prior ranking."
        return "The advisor was too pessimistic about the recipe and did not capture this run's favorable target, holdout, and regression balance."
    if target in {"will_be_accepted", "will_be_selected"} and kind == "false_positive":
        if target == "will_be_selected" and int(float(row.get("candidate_count_in_run") or 0)) > 1:
            return "The advisor treated eligibility like selection and likely missed stronger competing candidates in the same run."
        return "The advisor was too optimistic and likely missed a gate-specific failure such as weak holdout, regression damage, or another candidate winning selection."
    if benchmark in {"coding_contrastive", "tiny_repo_coding"}:
        return "Code-task behavior may depend on evaluator and function-family overlap that the current feature set only approximates."
    if rank_bucket == "rank4":
        return "Rank changes can alter capacity and interference; the advisor may need rank-by-benchmark interaction features."
    return "The current advisor mostly uses recipe priors and coarse buckets, so this case likely needs richer benchmark and family-level features."


def feature_recommendations(row: Outcome, target: str, kind: str) -> list[str]:
    recipe = str(row.get("candidate_recipe", "unknown"))
    recommendations = [
        "Add task-family conflict overlap features between target, holdout, and regression splits.",
        "Add per-family replay coverage and protected-regression counts.",
    ]
    if "high_lr" in recipe or str(row.get("learning_rate_bucket", "")) == "high":
        recommendations.append("Add learning-rate by replay-count and learning-rate by rank interaction features.")
    if recipe.startswith("naive_lora"):
        recommendations.append("Track target-only conservatism features such as low learning rate and small step count.")
    if recipe.startswith("replay_lora"):
        recommendations.append("Track replay quality, not only replay quantity.")
    if target == "will_be_selected":
        recommendations.append("Add candidate-set context features so the advisor can distinguish eligible from selected.")
    if kind == "false_negative":
        recommendations.append("Add near-conflict stress tags for cases the advisor currently misses.")
    return _unique(recommendations)


def _target_sections(disagreements: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for target in TARGETS:
        lines.extend(
            [
                f"### `{target}`",
                "",
                "#### False Positives",
                "",
                _disagreement_table(
                    [item for item in disagreements if item["target"] == target and item["kind"] == "false_positive"]
                ),
                "",
                "#### False Negatives",
                "",
                _disagreement_table(
                    [item for item in disagreements if item["target"] == target and item["kind"] == "false_negative"]
                ),
                "",
            ]
        )
    return lines


def _disagreement_table(items: list[dict[str, Any]], limit: int = 50) -> str:
    if not items:
        return "- none"
    lines = [
        "| Run | Candidate | Recipe | Benchmark | Families | Candidate set | Prior accept rank | Prior risk rank | Target delta | Holdout delta | Regression delta | Predicted | Score | Actual | Explanation | Recommendations |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|",
    ]
    for item in items[:limit]:
        row = item["row"]
        target = item["target"]
        lines.append(
            "| "
            + " | ".join(
                [
                    _code(row.get("run_id")),
                    _code(row.get("candidate_id")),
                    _code(row.get("candidate_recipe")),
                    _code(row.get("benchmark_name")),
                    _plain(_families(row)),
                    _fmt(row.get("candidate_count_in_run")),
                    _fmt(row.get("candidate_recipe_rank_by_prior_acceptance")),
                    _fmt(row.get("candidate_recipe_rank_by_prior_regression_risk")),
                    _fmt(row.get("target_delta")),
                    _fmt(row.get("holdout_delta")),
                    _fmt(row.get("regression_delta")),
                    _plain(row.get(f"predicted_{target}")),
                    _fmt(row.get(f"predicted_{target}_probability")),
                    _plain(row.get(f"actual_{target}")),
                    _plain(item["explanation"]),
                    _plain("; ".join(item["recommendations"])),
                ]
            )
            + " |"
        )
    if len(items) > limit:
        lines.append(f"| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | {len(items) - limit} more rows | ... |")
    return "\n".join(lines)


def _counts_table(disagreements: list[dict[str, Any]]) -> str:
    lines = ["| Target | False positives | False negatives |", "|---|---:|---:|"]
    for row in disagreement_counts(disagreements):
        lines.append(
            f"| `{row['target']}` | {row['false_positives']} | {row['false_negatives']} |"
        )
    return "\n".join(lines)


def _recommendation_summary(disagreements: list[dict[str, Any]]) -> str:
    if not disagreements:
        return "- No advisor disagreements found in the selected rows."
    counts: Counter[str] = Counter()
    for item in disagreements:
        counts.update(item["recommendations"])
    return "\n".join(f"- {text} ({count} cases)" for text, count in counts.most_common())


def _fixture_summary(disagreements: list[dict[str, Any]]) -> str:
    if not disagreements:
        return "- none"
    return _counts_table(disagreements)


def _families(row: Outcome) -> str:
    families = row.get("task_families")
    if isinstance(families, list):
        return ", ".join(str(item) for item in families)
    counts = row.get("task_family_counts")
    if isinstance(counts, dict):
        return ", ".join(str(key) for key in sorted(counts))
    return str(families or "unknown")


def _unique(values: list[str]) -> list[str]:
    seen = set()
    unique_values = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique_values.append(value)
    return unique_values


def _int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.3f}"  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(value)


def _code(value: object) -> str:
    return f"`{_plain(value)}`"


def _plain(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def main() -> None:
    parser = argparse.ArgumentParser(description="Report Phase 2E advisor disagreement cases.")
    parser.add_argument("--outcomes", required=True, help="Path to Phase 1 candidate outcome JSONL.")
    parser.add_argument("--out", required=True, help="Markdown report output path.")
    parser.add_argument("--exclude-run-id-prefix", default="advisor-test", help="Run ID prefix to exclude from primary metrics.")
    parser.add_argument("--benchmark-filter", default=None, help="Optional benchmark_name filter for primary metrics.")
    parser.add_argument("--real-runs-only", default="true", help="Whether primary metrics should exclude fixture/test rows.")
    args = parser.parse_args()

    rows = load_outcomes(args.outcomes)
    out_path = write_report(
        generate_report(
            rows,
            exclude_run_id_prefix=args.exclude_run_id_prefix,
            benchmark_filter=args.benchmark_filter,
            real_runs_only=str(args.real_runs_only).lower() != "false",
        ),
        args.out,
    )
    print(f"phase2 advisor disagreements wrote {out_path}")


if __name__ == "__main__":
    main()
