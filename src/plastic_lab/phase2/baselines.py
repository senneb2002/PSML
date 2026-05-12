from __future__ import annotations

from typing import Callable

from plastic_lab.phase2.dataset import Outcome, rows_by_run


Chooser = Callable[[list[Outcome]], Outcome | None]


def evaluate_baselines(rows: list[Outcome]) -> list[dict[str, object]]:
    priors = _acceptance_priors(rows)
    baselines: list[tuple[str, Chooser]] = [
        ("always choose replay_lora", lambda items: _first_type(items, "replay_lora")),
        ("always choose naive_lora", lambda items: _first_type(items, "naive_lora")),
        ("choose candidate with most replay examples", _most_replay_examples),
        (
            "choose candidate with highest prior acceptance rate by candidate type",
            lambda items: _highest_prior_acceptance(items, priors),
        ),
    ]
    return [_evaluate(name, chooser, rows) for name, chooser in baselines]


def _evaluate(name: str, chooser: Chooser, rows: list[Outcome]) -> dict[str, object]:
    chosen: list[Outcome] = []
    for items in rows_by_run(rows).values():
        row = chooser(items)
        if row is not None:
            chosen.append(row)
    total = len(chosen)
    selected_matches = sum(1 for row in chosen if bool(row.get("selected", False)))
    return {
        "baseline": name,
        "evaluated_runs": total,
        "selected_matches": selected_matches,
        "selection_accuracy": selected_matches / total if total else 0.0,
        "average_target_delta": _average(chosen, "target_delta"),
        "average_holdout_delta": _average(chosen, "holdout_delta"),
        "average_regression_delta": _average(chosen, "regression_delta"),
    }


def _first_type(rows: list[Outcome], candidate_type: str) -> Outcome | None:
    return next((row for row in rows if row.get("canonical_candidate_type") == candidate_type), None)


def _most_replay_examples(rows: list[Outcome]) -> Outcome | None:
    if not rows:
        return None
    return max(rows, key=lambda row: (int(row.get("replay_examples_used") or 0), str(row.get("candidate_id", ""))))


def _highest_prior_acceptance(rows: list[Outcome], priors: dict[str, float]) -> Outcome | None:
    if not rows:
        return None
    return max(
        rows,
        key=lambda row: (
            priors.get(str(row.get("canonical_candidate_type", "unknown")), 0.0),
            int(row.get("replay_examples_used") or 0),
            str(row.get("candidate_id", "")),
        ),
    )


def _acceptance_priors(rows: list[Outcome]) -> dict[str, float]:
    groups: dict[str, list[Outcome]] = {}
    for row in rows:
        groups.setdefault(str(row.get("canonical_candidate_type", "unknown")), []).append(row)
    return {
        candidate_type: sum(1 for row in items if bool(row.get("eligible", False))) / len(items)
        for candidate_type, items in groups.items()
        if items
    }


def _average(rows: list[Outcome], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else 0.0

