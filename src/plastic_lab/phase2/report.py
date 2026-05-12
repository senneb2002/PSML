from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from plastic_lab.phase2.baselines import evaluate_baselines
from plastic_lab.phase2.dataset import (
    Outcome,
    candidate_type_stats,
    dataset_summary,
    grouped_stats,
    load_outcomes,
)
from plastic_lab.phase2.features import context_feature_summary, label_summary


def generate_report(rows: list[Outcome]) -> str:
    summary = dataset_summary(rows)
    stats = candidate_type_stats(rows)
    baselines = evaluate_baselines(rows)
    labels = label_summary(rows)
    warnings = data_quality_warnings(rows, summary)
    sections = [
        "# Phase 2A Outcome Analysis",
        "",
        "Phase 2A analyzes Phase 1 candidate outcomes offline. It does not train a learned annotator.",
        "",
        "## Dataset Summary",
        "",
        f"- Candidate outcomes: {summary['candidate_outcomes']}",
        f"- Runs: {summary['run_count']}",
        f"- Benchmarks represented: {', '.join(f'`{item}`' for item in summary['benchmarks'])}",
        f"- Candidate types: {', '.join(f'`{item}`' for item in summary['candidate_types'])}",
        f"- Accepted / rejected: {summary['accepted_count']} / {summary['rejected_count']}",
        f"- Selected / not selected: {summary['selected_count']} / {summary['not_selected_count']}",
        "",
        "## Candidate-Type Stats",
        "",
        _stats_table(stats, "candidate_type", "Candidate type"),
        "",
        "## Candidate Recipe Stats",
        "",
        _stats_table(grouped_stats(rows, "candidate_recipe", "candidate_recipe"), "candidate_recipe", "Candidate recipe"),
        "",
        "## Diversity Group Stats",
        "",
        "### Learning Rate Bucket",
        "",
        _stats_table(grouped_stats(rows, "learning_rate_bucket", "learning_rate_bucket"), "learning_rate_bucket", "Learning rate bucket"),
        "",
        "### Replay Count Bucket",
        "",
        _stats_table(grouped_stats(rows, "replay_count_bucket", "replay_count_bucket"), "replay_count_bucket", "Replay count bucket"),
        "",
        "### LoRA Rank",
        "",
        _stats_table(grouped_stats(rows, "lora_rank", "lora_rank"), "lora_rank", "LoRA rank"),
        "",
        "### LoRA Rank Bucket",
        "",
        _stats_table(grouped_stats(rows, "lora_rank_bucket", "lora_rank_bucket"), "lora_rank_bucket", "LoRA rank bucket"),
        "",
        "### Benchmark",
        "",
        _stats_table(grouped_stats(rows, "benchmark_name", "benchmark"), "benchmark", "Benchmark"),
        "",
        "## Task And Candidate-Set Context Features",
        "",
        _context_feature_table(context_feature_summary(rows)),
        "",
        "## Benchmark Balance",
        "",
        _benchmark_balance_section(rows),
        "",
        "## Simple Predictive Baselines",
        "",
        _baseline_table(baselines),
        "",
        "## Label Targets For Future Learned Annotator",
        "",
        _label_table(labels),
        "",
        "## Data-Quality Warnings",
        "",
        _warnings_list(warnings),
        "",
    ]
    return "\n".join(sections)


def write_report(markdown: str, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def data_quality_warnings(rows: list[Outcome], summary: dict[str, Any] | None = None) -> list[str]:
    summary = summary or dataset_summary(rows)
    warnings: list[str] = []
    if int(summary["candidate_outcomes"]) < 50:
        warnings.append("too few examples: fewer than 50 candidate outcomes")
    benchmark_counts: dict[str, int] = {}
    for row in rows:
        benchmark_counts[str(row.get("benchmark_name", "unknown"))] = (
            benchmark_counts.get(str(row.get("benchmark_name", "unknown")), 0) + 1
        )
    if benchmark_counts and max(benchmark_counts.values()) / len(rows) > 0.5:
        warnings.append("benchmark leakage: one benchmark dominates more than half of the rows")
    candidate_ids = [str(row.get("candidate_id", "")) for row in rows]
    if len(set(candidate_ids)) < len(candidate_ids) or "toy_tasks" in benchmark_counts:
        warnings.append("repeated synthetic tasks: duplicate candidates or toy benchmark rows are present")
    selected_rate = (
        int(summary["selected_count"]) / int(summary["candidate_outcomes"])
        if int(summary["candidate_outcomes"])
        else 0.0
    )
    accepted_rate = (
        int(summary["accepted_count"]) / int(summary["candidate_outcomes"])
        if int(summary["candidate_outcomes"])
        else 0.0
    )
    if selected_rate < 0.2 or selected_rate > 0.8 or accepted_rate < 0.2 or accepted_rate > 0.8:
        warnings.append("class imbalance: accepted or selected labels are highly skewed")
    else:
        warnings.append("class imbalance: not detected for accepted/selected labels")
    if not warnings:
        warnings.append("no major data-quality warnings detected")
    return warnings


def benchmark_balance(rows: list[Outcome]) -> list[dict[str, Any]]:
    total = len(rows)
    counts: dict[str, int] = {}
    for row in rows:
        benchmark = str(row.get("benchmark_name", "unknown") or "unknown")
        counts[benchmark] = counts.get(benchmark, 0) + 1
    return [
        {
            "benchmark": benchmark,
            "count": count,
            "percentage": count / total if total else 0.0,
            "exceeds_50_percent": (count / total if total else 0.0) > 0.5,
        }
        for benchmark, count in sorted(counts.items())
    ]


def suggested_next_benchmark(rows: list[Outcome]) -> str:
    preferred = [
        "symbolic_contrastive",
        "coding_contrastive",
        "tiny_repo_coding",
    ]
    counts = {item["benchmark"]: int(item["count"]) for item in benchmark_balance(rows)}
    for benchmark in preferred:
        if benchmark not in counts:
            return benchmark
    if not counts:
        return "symbolic_contrastive"
    return min(counts, key=counts.get)


def _benchmark_balance_section(rows: list[Outcome]) -> str:
    balance = benchmark_balance(rows)
    lines = [
        "| Benchmark | Count | Percentage of total | Warning |",
        "|---|---:|---:|---|",
    ]
    for row in balance:
        warning = "exceeds 50%" if row["exceeds_50_percent"] else ""
        lines.append(
            f"| `{row['benchmark']}` | {row['count']} | {_fmt(row['percentage'])} | {warning} |"
        )
    dominant = [row["benchmark"] for row in balance if row["exceeds_50_percent"]]
    if dominant:
        lines.append("")
        lines.append(f"Warning: benchmark imbalance detected for `{dominant[0]}`.")
    lines.append("")
    lines.append(f"Suggested next benchmark to run: `{suggested_next_benchmark(rows)}`.")
    return "\n".join(lines)


def _stats_table(stats: list[dict[str, Any]], key: str, label: str) -> str:
    lines = [
        f"| {label} | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in stats:
        reasons = ", ".join(f"{key}={value}" for key, value in row["reject_reason_counts"].items())
        lines.append(
            f"| `{row.get(key, row.get('group', 'unknown'))}` | {row['count']} | {_fmt(row['acceptance_rate'])} | "
            f"{_fmt(row['selection_rate'])} | {_fmt(row['average_target_delta'])} | "
            f"{_fmt(row['average_holdout_delta'])} | {_fmt(row['average_regression_delta'])} | "
            f"{reasons} |"
        )
    return "\n".join(lines)


def _baseline_table(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Baseline | Evaluated runs | Selected matches | Selection accuracy | Avg target delta | Avg holdout delta | Avg regression delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['baseline']} | {row['evaluated_runs']} | {row['selected_matches']} | "
            f"{_fmt(row['selection_accuracy'])} | {_fmt(row['average_target_delta'])} | "
            f"{_fmt(row['average_holdout_delta'])} | {_fmt(row['average_regression_delta'])} |"
        )
    return "\n".join(lines)


def _label_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Label | Positive | Negative | Positive rate |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['label']}` | {row['positive']} | {row['negative']} | {_fmt(row['positive_rate'])} |"
        )
    return "\n".join(lines)


def _context_feature_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Candidate recipe | Count | Avg target/regression overlap | Avg replay target coverage | Avg replay regression coverage | Avg replay quality | Avg candidates/run |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['candidate_recipe']}` | {row['count']} | "
            f"{_fmt(row['avg_target_regression_family_overlap_ratio'])} | "
            f"{_fmt(row['avg_replay_target_family_coverage_ratio'])} | "
            f"{_fmt(row['avg_replay_regression_family_coverage_ratio'])} | "
            f"{_fmt(row['avg_replay_quality_score_v0'])} | "
            f"{_fmt(row['avg_candidate_count_in_run'])} |"
        )
    return "\n".join(lines)


def _warnings_list(warnings: list[str]) -> str:
    return "\n".join(f"- {warning}" for warning in warnings)


def _fmt(value: object) -> str:
    return f"{float(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 1 candidate outcomes for Phase 2A.")
    parser.add_argument("--outcomes", required=True, help="Path to Phase 1 candidate outcome JSONL.")
    parser.add_argument("--out", required=True, help="Markdown report output path.")
    args = parser.parse_args()

    rows = load_outcomes(args.outcomes)
    out_path = write_report(generate_report(rows), args.out)
    print(f"phase2 outcome analysis wrote {out_path}")


if __name__ == "__main__":
    main()
