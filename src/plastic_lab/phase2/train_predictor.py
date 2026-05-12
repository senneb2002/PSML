from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from plastic_lab.phase2.dataset import Outcome, load_outcomes
from plastic_lab.phase2.evaluate_predictor import (
    classification_metrics,
    data_quality_warnings,
    evaluate_baseline_predictions,
)
from plastic_lab.phase2.predictor import PREDICTOR_TARGETS, build_predictor, grouped_split, target_labels


def train_and_evaluate(
    rows: list[Outcome],
    target: str,
    group_by: str = "run_id",
) -> dict[str, Any]:
    if target not in PREDICTOR_TARGETS:
        raise ValueError(f"Unsupported predictor target: {target}")
    split = grouped_split(rows, group_by=group_by)
    predictor = build_predictor(split.train, target)
    predictions = predictor.predict(split.test)
    y_true = target_labels(split.test, target)
    return {
        "target": target,
        "predictor_name": predictor.name,
        "split_group_by": split.group_by,
        "train_rows": len(split.train),
        "test_rows": len(split.test),
        "metrics": classification_metrics(y_true, predictions),
        "baselines": evaluate_baseline_predictions(split.train, split.test, target),
        "warnings": data_quality_warnings(rows, split.group_by, split.warning),
    }


def generate_predictor_report(rows: list[Outcome], result: dict[str, Any]) -> str:
    lines = [
        "# Phase 2C Offline Predictor Report",
        "",
        "This report trains and evaluates an offline predictor over Phase 1 candidate outcomes. It does not control Phase 1 decisions.",
        "",
        "## Dataset",
        "",
        f"- Candidate outcomes: {len(rows)}",
        f"- Target: `{result['target']}`",
        f"- Predictor: `{result['predictor_name']}`",
        f"- Split group: `{result['split_group_by']}`",
        f"- Train rows: {result['train_rows']}",
        f"- Test rows: {result['test_rows']}",
        "",
        "## Predictor Metrics",
        "",
        _metrics_table([{"name": "offline predictor", **result["metrics"]}]),
        "",
        "## Baseline Comparison",
        "",
        _metrics_table([{"name": row["baseline"], **row} for row in result["baselines"]]),
        "",
        "## Data-Quality Warnings",
        "",
        "\n".join(f"- {warning}" for warning in result["warnings"]),
        "",
    ]
    return "\n".join(lines)


def write_report(markdown: str, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path


def _metrics_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        matrix = row["confusion_matrix"]
        lines.append(
            f"| {row['name']} | {_fmt(row['accuracy'])} | {_fmt(row['precision'])} | "
            f"{_fmt(row['recall'])} | {_fmt(row['f1'])} | {matrix['tp']} | {matrix['tn']} | "
            f"{matrix['fp']} | {matrix['fn']} |"
        )
    return "\n".join(lines)


def _fmt(value: object) -> str:
    return f"{float(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an offline Phase 2C candidate outcome predictor.")
    parser.add_argument("--outcomes", required=True, help="Path to Phase 1 candidate outcome JSONL.")
    parser.add_argument("--target", required=True, choices=sorted(PREDICTOR_TARGETS), help="Prediction target.")
    parser.add_argument("--out", required=True, help="Markdown report output path.")
    parser.add_argument("--group-by", default="run_id", choices=["run_id", "benchmark_name"], help="Grouped split key.")
    args = parser.parse_args()

    rows = load_outcomes(args.outcomes)
    result = train_and_evaluate(rows, args.target, group_by=args.group_by)
    out_path = write_report(generate_predictor_report(rows, result), args.out)
    print(f"phase2 predictor report wrote {out_path}")


if __name__ == "__main__":
    main()
