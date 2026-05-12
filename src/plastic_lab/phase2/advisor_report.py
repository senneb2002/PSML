from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from plastic_lab.phase2.dataset import Outcome, load_outcomes
from plastic_lab.phase2.features import CONTEXT_FEATURE_FIELDS


TARGETS = ["will_regress", "will_be_accepted", "will_be_selected"]
REQUIRED_METADATA_FIELDS = [
    "candidate_recipe",
    "canonical_candidate_type",
    "training_selection",
    "benchmark_name",
    "run_id",
    "seed",
    "learning_rate",
    "learning_rate_bucket",
    "replay_examples_used",
    "replay_count_bucket",
    "lora_rank",
    "lora_rank_bucket",
    "train_examples_used",
    "optimizer_steps",
]


def generate_report(
    rows: list[Outcome],
    exclude_run_id_prefix: str = "advisor-test",
    benchmark_filter: str | None = None,
    real_runs_only: bool = True,
) -> str:
    normalized_rows = normalize_advisor_rows(rows)
    predicted_all = [row for row in normalized_rows if row.get("predictor_name")]
    real_rows, fixture_rows = split_real_fixture_rows(predicted_all, exclude_run_id_prefix)
    filtered_rows = apply_report_filters(
        real_rows if real_runs_only else predicted_all,
        exclude_run_id_prefix=exclude_run_id_prefix if real_runs_only else "",
        benchmark_filter=benchmark_filter,
    )
    missing_rows = rows_with_missing_metadata(filtered_rows)
    missing_recipe_count = missing_candidate_recipe_count(filtered_rows)
    high_mid_bucket_warnings = high_mid_bucket_calibration_warnings(filtered_rows)
    coverage_warnings = context_feature_coverage_warnings(filtered_rows)
    lines = [
        "# Phase 2D Advisor Calibration",
        "",
        "This report evaluates prediction-before-evaluation advisor annotations. The advisor is observational only and does not control Phase 1 decisions.",
        "",
        "## Summary",
        "",
        f"- Outcome rows: {len(rows)}",
        f"- Rows with advisor predictions: {len(predicted_all)}",
        f"- Real experiment advisor rows in primary metrics: {len(filtered_rows)}",
        f"- Test/fixture advisor rows separated: {len(fixture_rows)}",
        f"- Excluded run ID prefix: `{exclude_run_id_prefix}`" if exclude_run_id_prefix else "- Excluded run ID prefix: none",
        f"- Benchmark filter: `{benchmark_filter}`" if benchmark_filter else "- Benchmark filter: none",
        f"- Real runs only: {real_runs_only}",
        f"- Rows missing candidate_recipe: {missing_recipe_count}",
        "",
        "## Real Experiment Advisor Metrics",
        "",
        _advisor_metrics_section(filtered_rows),
        "",
        "## Test/Fixture Advisor Metrics",
        "",
        _advisor_metrics_section(fixture_rows),
        "",
        "## Metadata Quality",
        "",
        f"- Rows with missing metadata: {len(missing_rows)}",
        f"- Missing candidate_recipe count: {missing_recipe_count}",
        *(["- Warning: missing candidate_recipe is present."] if missing_recipe_count > 0 else []),
        *[f"- Warning: {warning}" for warning in high_mid_bucket_warnings],
        *[f"- Warning: {warning}" for warning in coverage_warnings],
        "",
        _missing_metadata_table(missing_rows),
        "",
    ]
    return "\n".join(lines)


def write_report(markdown: str, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def apply_report_filters(
    rows: list[Outcome],
    exclude_run_id_prefix: str = "",
    benchmark_filter: str | None = None,
) -> list[Outcome]:
    filtered = []
    for row in rows:
        run_id = str(row.get("run_id", ""))
        benchmark = str(row.get("benchmark_name", ""))
        if exclude_run_id_prefix and run_id.startswith(exclude_run_id_prefix):
            continue
        if benchmark_filter and benchmark != benchmark_filter:
            continue
        filtered.append(row)
    return filtered


def split_real_fixture_rows(
    rows: list[Outcome],
    fixture_run_id_prefix: str = "advisor-test",
) -> tuple[list[Outcome], list[Outcome]]:
    fixture_rows = [
        row for row in rows
        if _is_fixture_row(row, fixture_run_id_prefix)
    ]
    fixture_ids = {id(row) for row in fixture_rows}
    real_rows = [row for row in rows if id(row) not in fixture_ids]
    return real_rows, fixture_rows


def _is_fixture_row(row: Outcome, fixture_run_id_prefix: str) -> bool:
    run_id = str(row.get("run_id", ""))
    checkpoint = str(row.get("checkpoint_path", ""))
    if fixture_run_id_prefix and run_id.startswith(fixture_run_id_prefix):
        return True
    return run_id.startswith("test_") or "test_runs" in checkpoint


def accuracy_by_target(rows: list[Outcome]) -> list[dict[str, Any]]:
    table = []
    for target in TARGETS:
        correct_key = f"prediction_correct_{target}"
        items = [row for row in rows if correct_key in row]
        correct = sum(1 for row in items if bool(row.get(correct_key, False)))
        table.append(
            {
                "target": target,
                "count": len(items),
                "correct": correct,
                "accuracy": correct / len(items) if items else 0.0,
            }
        )
    return table


def normalize_advisor_rows(rows: list[Outcome]) -> list[Outcome]:
    normalized = []
    for row in rows:
        next_row = dict(row)
        candidate_id = str(next_row.get("candidate_id", ""))
        recipe = normalize_candidate_recipe(str(next_row.get("candidate_recipe", "") or ""), candidate_id)
        next_row["candidate_recipe"] = recipe
        if not next_row.get("canonical_candidate_type"):
            next_row["canonical_candidate_type"] = (
                "naive_lora" if recipe.startswith("naive_lora") else
                "replay_lora" if recipe.startswith("replay_lora") or recipe.startswith("rank") else
                "unknown"
            )
        if not next_row.get("training_selection"):
            next_row["training_selection"] = "target_only" if recipe.startswith("naive_lora") else "target_plus_replay"
        normalized.append(next_row)
    return normalized


def normalize_candidate_recipe(value: str, candidate_id: str = "") -> str:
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


def rows_with_missing_metadata(rows: list[Outcome]) -> list[dict[str, Any]]:
    missing_rows = []
    for row in rows:
        missing = [
            field for field in REQUIRED_METADATA_FIELDS
            if row.get(field) is None or row.get(field) == ""
        ]
        if missing:
            missing_rows.append(
                {
                    "run_id": row.get("run_id", "unknown"),
                    "candidate_id": row.get("candidate_id", "unknown"),
                    "missing_fields": missing,
                }
            )
    return missing_rows


def missing_candidate_recipe_count(rows: list[Outcome]) -> int:
    return sum(1 for row in rows if normalize_candidate_recipe(str(row.get("candidate_recipe", "") or ""), str(row.get("candidate_id", ""))) == "unknown")


def calibration_buckets(rows: list[Outcome]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        for target in TARGETS:
            probability = row.get(f"predicted_{target}_probability")
            actual = row.get(f"actual_{target}")
            if probability is None or actual is None:
                continue
            probability_f = float(probability)
            bucket = _probability_bucket(probability_f)
            error = abs(probability_f - (1.0 if bool(actual) else 0.0))
            buckets[(target, bucket)].append(error)
    return [
        {
            "target": target,
            "bucket": bucket,
            "count": len(errors),
            "avg_calibration_error": sum(errors) / len(errors) if errors else 0.0,
        }
        for (target, bucket), errors in sorted(buckets.items())
    ]


def binary_risk_buckets(rows: list[Outcome]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for row in rows:
        for target in TARGETS:
            predicted = row.get(f"predicted_{target}")
            actual = row.get(f"actual_{target}")
            if predicted is None or actual is None:
                continue
            bucket = "predicted_high_risk" if bool(predicted) else "predicted_low_risk"
            buckets[(target, bucket)].append(bool(actual))
    return [
        {
            "target": target,
            "risk_bucket": bucket,
            "count": len(values),
            "actual_positive_rate": sum(1 for value in values if value) / len(values) if values else 0.0,
        }
        for (target, bucket), values in sorted(buckets.items())
    ]


def high_mid_bucket_calibration_warnings(rows: list[Outcome], threshold: float = 0.4) -> list[str]:
    warnings = []
    for row in calibration_buckets(rows):
        if row["bucket"] == "0.5-0.6" and float(row["avg_calibration_error"]) > threshold:
            warnings.append(
                f"heuristic score bucket 0.5-0.6 has high calibration error for {row['target']} ({_fmt(row['avg_calibration_error'])})"
            )
    return warnings


def false_positive_negative_counts(rows: list[Outcome]) -> list[dict[str, Any]]:
    table = []
    for target in TARGETS:
        predicted_key = f"predicted_{target}"
        actual_key = f"actual_{target}"
        items = [row for row in rows if predicted_key in row and actual_key in row]
        fp = sum(1 for row in items if bool(row[predicted_key]) and not bool(row[actual_key]))
        fn = sum(1 for row in items if not bool(row[predicted_key]) and bool(row[actual_key]))
        table.append({"target": target, "false_positives": fp, "false_negatives": fn})
    return table


def _accuracy_table(rows: list[Outcome]) -> str:
    lines = ["| Target | Count | Correct | Accuracy |", "|---|---:|---:|---:|"]
    for row in accuracy_by_target(rows):
        lines.append(f"| `{row['target']}` | {row['count']} | {row['correct']} | {_fmt(row['accuracy'])} |")
    return "\n".join(lines)


def _advisor_metrics_section(rows: list[Outcome]) -> str:
    return "\n".join(
        [
            "### Prediction Accuracy By Target",
            "",
            _accuracy_table(rows),
            "",
            "### Binary Risk Buckets",
            "",
            _binary_risk_bucket_table(rows),
            "",
            "### Heuristic Score Buckets",
            "",
            _calibration_table(rows),
            "",
            "Advisor scores are heuristic/prior scores unless the predictor explicitly provides calibrated probabilities.",
            "",
            "### False Positives / False Negatives",
            "",
            _error_table(rows),
            "",
            "### Predictor Warned But Candidate Passed",
            "",
            _case_list(_warned_but_passed(rows)),
            "",
            "### Predictor Missed Regression",
            "",
            _case_list(_missed_regression(rows)),
            "",
            "### Benchmark-Level Accuracy",
            "",
            _group_accuracy_table(rows, "benchmark_name", "Benchmark"),
            "",
            "### Recipe-Level Accuracy",
            "",
            _group_accuracy_table(rows, "candidate_recipe", "Candidate recipe"),
            "",
            "### Candidate-Set And Task-Context Feature Coverage",
            "",
            _context_feature_coverage_table(rows),
        ]
    )


def _calibration_table(rows: list[Outcome]) -> str:
    lines = ["| Target | Heuristic score bucket | Count | Avg score error |", "|---|---|---:|---:|"]
    for row in calibration_buckets(rows):
        lines.append(
            f"| `{row['target']}` | `{row['bucket']}` | {row['count']} | {_fmt(row['avg_calibration_error'])} |"
        )
    return "\n".join(lines)


def _binary_risk_bucket_table(rows: list[Outcome]) -> str:
    lines = ["| Target | Binary risk bucket | Count | Actual positive rate |", "|---|---|---:|---:|"]
    for row in binary_risk_buckets(rows):
        lines.append(
            f"| `{row['target']}` | `{row['risk_bucket']}` | {row['count']} | {_fmt(row['actual_positive_rate'])} |"
        )
    return "\n".join(lines)


def _error_table(rows: list[Outcome]) -> str:
    lines = ["| Target | False positives | False negatives |", "|---|---:|---:|"]
    for row in false_positive_negative_counts(rows):
        lines.append(f"| `{row['target']}` | {row['false_positives']} | {row['false_negatives']} |")
    return "\n".join(lines)


def _group_accuracy_table(rows: list[Outcome], field: str, label: str) -> str:
    groups: dict[str, list[Outcome]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(field, "unknown") or "unknown")].append(row)
    lines = [f"| {label} | Target | Count | Accuracy |", "|---|---|---:|---:|"]
    for group, items in sorted(groups.items()):
        for target_row in accuracy_by_target(items):
            lines.append(
                f"| `{group}` | `{target_row['target']}` | {target_row['count']} | {_fmt(target_row['accuracy'])} |"
            )
    return "\n".join(lines)


def _context_feature_coverage_table(rows: list[Outcome]) -> str:
    lines = ["| Feature | Present rows | Coverage |", "|---|---:|---:|"]
    for item in context_feature_coverage(rows):
        lines.append(f"| `{item['feature']}` | {item['present']} | {_fmt(item['coverage'])} |")
    return "\n".join(lines)


def context_feature_coverage(rows: list[Outcome]) -> list[dict[str, Any]]:
    total = len(rows)
    return [
        {
            "feature": field,
            "present": sum(1 for row in rows if _has_present_value(row.get(field))),
            "total": total,
            "coverage": (
                sum(1 for row in rows if _has_present_value(row.get(field))) / total
                if total
                else 0.0
            ),
        }
        for field in CONTEXT_FEATURE_FIELDS
    ]


def context_feature_coverage_warnings(rows: list[Outcome], threshold: float = 0.9) -> list[str]:
    warnings = []
    for item in context_feature_coverage(rows):
        if item["total"] and float(item["coverage"]) < threshold:
            warnings.append(
                f"Phase 2F feature `{item['feature']}` coverage is below 90% "
                f"({item['present']}/{item['total']}, {_fmt(item['coverage'])})"
            )
    return warnings


def _has_present_value(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value != ""
    if isinstance(value, (list, tuple, set, dict)):
        return True
    return True


def _missing_metadata_table(rows: list[dict[str, Any]], limit: int = 20) -> str:
    if not rows:
        return "No rows are missing required advisor metadata."
    lines = [
        "| Run ID | Candidate ID | Missing fields |",
        "|---|---|---|",
    ]
    for row in rows[:limit]:
        lines.append(
            f"| `{row['run_id']}` | `{row['candidate_id']}` | `{', '.join(row['missing_fields'])}` |"
        )
    if len(rows) > limit:
        lines.append(f"| ... | ... | {len(rows) - limit} more rows |")
    return "\n".join(lines)


def _warned_but_passed(rows: list[Outcome]) -> list[Outcome]:
    return [
        row for row in rows
        if row.get("predicted_will_regress") is True and row.get("actual_will_be_accepted") is True
    ]


def _missed_regression(rows: list[Outcome]) -> list[Outcome]:
    return [
        row for row in rows
        if row.get("predicted_will_regress") is False and row.get("actual_will_regress") is True
    ]


def _case_list(rows: list[Outcome], limit: int = 10) -> str:
    if not rows:
        return "- none"
    return "\n".join(
        f"- `{row.get('run_id')}` / `{row.get('candidate_id')}` / `{row.get('candidate_recipe', 'unknown')}`"
        for row in rows[:limit]
    )


def _probability_bucket(value: float) -> str:
    lower = int(max(0.0, min(0.999, value)) * 10) / 10
    upper = lower + 0.1
    return f"{lower:.1f}-{upper:.1f}"


def _fmt(value: object) -> str:
    return f"{float(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Report Phase 2D advisor calibration.")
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
    print(f"phase2 advisor calibration wrote {out_path}")


if __name__ == "__main__":
    main()
