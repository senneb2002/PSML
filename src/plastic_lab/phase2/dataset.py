from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


Outcome = dict[str, Any]


def load_outcomes(path: str | Path) -> list[Outcome]:
    outcome_path = Path(path)
    rows: list[Outcome] = []
    for line_number, line in enumerate(outcome_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object on line {line_number} of {outcome_path}")
        rows.append(payload)
    return rows


def dataset_summary(rows: list[Outcome]) -> dict[str, Any]:
    return {
        "candidate_outcomes": len(rows),
        "benchmarks": sorted({str(row.get("benchmark_name", "unknown")) for row in rows}),
        "candidate_types": sorted({str(row.get("canonical_candidate_type", "unknown")) for row in rows}),
        "accepted_count": sum(1 for row in rows if bool(row.get("eligible", False))),
        "rejected_count": sum(1 for row in rows if not bool(row.get("eligible", False))),
        "selected_count": sum(1 for row in rows if bool(row.get("selected", False))),
        "not_selected_count": sum(1 for row in rows if not bool(row.get("selected", False))),
        "run_count": len({str(row.get("run_id", "unknown")) for row in rows}),
    }


def candidate_type_stats(rows: list[Outcome]) -> list[dict[str, Any]]:
    return grouped_stats(rows, "canonical_candidate_type", "candidate_type")


def grouped_stats(rows: list[Outcome], field: str, label: str | None = None) -> list[dict[str, Any]]:
    label = label or field
    groups: dict[str, list[Outcome]] = {}
    for row in rows:
        groups.setdefault(str(row.get(field, "unknown") or "unknown"), []).append(row)
    return [_group_row(label, group_value, items) for group_value, items in sorted(groups.items())]


def reject_reason_counts(rows: list[Outcome]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        reason = str(row.get("reject_reason", "") or "")
        if reason:
            for part in reason.split(";"):
                if part:
                    counts[part] += 1
    return dict(sorted(counts.items()))


def rows_by_run(rows: list[Outcome]) -> dict[str, list[Outcome]]:
    groups: dict[str, list[Outcome]] = {}
    for row in rows:
        groups.setdefault(str(row.get("run_id", "unknown")), []).append(row)
    return groups


def _group_row(label: str, group_value: str, rows: list[Outcome]) -> dict[str, Any]:
    count = len(rows)
    return {
        label: group_value,
        "group": group_value,
        "count": count,
        "acceptance_rate": _rate(sum(1 for row in rows if bool(row.get("eligible", False))), count),
        "selection_rate": _rate(sum(1 for row in rows if bool(row.get("selected", False))), count),
        "average_target_delta": _average(rows, "target_delta"),
        "average_holdout_delta": _average(rows, "holdout_delta"),
        "average_regression_delta": _average(rows, "regression_delta"),
        "reject_reason_counts": reject_reason_counts(rows),
    }


def _average(rows: list[Outcome], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0
