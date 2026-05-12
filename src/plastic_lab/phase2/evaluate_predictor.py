from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from plastic_lab.phase2.dataset import Outcome, rows_by_run
from plastic_lab.phase2.features import label_targets


def classification_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth and pred)
    tn = sum(1 for truth, pred in zip(y_true, y_pred) if not truth and not pred)
    fp = sum(1 for truth, pred in zip(y_true, y_pred) if not truth and pred)
    fn = sum(1 for truth, pred in zip(y_true, y_pred) if truth and not pred)
    total = len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def evaluate_baseline_predictions(
    train_rows: list[Outcome],
    test_rows: list[Outcome],
    target: str,
) -> list[dict[str, Any]]:
    y_true = [label_targets(row)[target] for row in test_rows]
    baselines = {
        "always choose replay_lora": _always_replay(test_rows),
        "prior acceptance rate by candidate type": _prior_by_field(train_rows, test_rows, target, "canonical_candidate_type"),
        "prior acceptance rate by candidate recipe": _prior_by_field(train_rows, test_rows, target, "candidate_recipe"),
        "most replay examples": _most_replay_examples(test_rows),
    }
    return [
        {"baseline": name, **classification_metrics(y_true, predictions)}
        for name, predictions in baselines.items()
    ]


def data_quality_warnings(rows: list[Outcome], split_group_by: str, split_warning: str = "") -> list[str]:
    warnings: list[str] = []
    if split_warning:
        warnings.append(split_warning)
    if len(rows) < 50:
        warnings.append("too few examples: fewer than 50 candidate outcomes")
    benchmark_counts = Counter(str(row.get("benchmark_name", "unknown") or "unknown") for row in rows)
    if benchmark_counts and max(benchmark_counts.values()) / len(rows) > 0.5:
        warnings.append("benchmark leakage likely: one benchmark exceeds 50% of candidate rows")
    if split_group_by == "benchmark_name" and len(benchmark_counts) < 3:
        warnings.append("benchmark grouped split has fewer than three benchmarks")
    run_count = len({str(row.get("run_id", "unknown") or "unknown") for row in rows})
    if run_count < 5:
        warnings.append("few run groups: grouped evaluation may be unstable")
    return warnings or ["no major data-quality warnings detected"]


def _always_replay(rows: list[Outcome]) -> list[bool]:
    return [str(row.get("canonical_candidate_type", "")) == "replay_lora" for row in rows]


def _prior_by_field(
    train_rows: list[Outcome],
    test_rows: list[Outcome],
    target: str,
    field: str,
) -> list[bool]:
    global_rate = _positive_rate(train_rows, target)
    rates: dict[str, float] = {}
    groups: dict[str, list[Outcome]] = defaultdict(list)
    for row in train_rows:
        groups[str(row.get(field, "unknown") or "unknown")].append(row)
    for key, rows in groups.items():
        rates[key] = _positive_rate(rows, target)
    return [
        rates.get(str(row.get(field, "unknown") or "unknown"), global_rate) >= 0.5
        for row in test_rows
    ]


def _most_replay_examples(rows: list[Outcome]) -> list[bool]:
    selected_ids: set[int] = set()
    for group_rows in rows_by_run(rows).values():
        if not group_rows:
            continue
        best = max(
            enumerate(group_rows),
            key=lambda item: (int(item[1].get("replay_examples_used") or 0), str(item[1].get("candidate_id", ""))),
        )
        selected_ids.add(id(best[1]))
    return [id(row) in selected_ids for row in rows]


def _positive_rate(rows: list[Outcome], target: str) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if label_targets(row)[target]) / len(rows)

