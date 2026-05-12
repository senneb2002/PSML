from __future__ import annotations

from collections import Counter
from typing import Any

from plastic_lab.phase2.dataset import Outcome


def label_targets(row: Outcome) -> dict[str, bool]:
    target_delta = float(row.get("target_delta") or 0.0)
    holdout_delta = float(row.get("holdout_delta") or 0.0)
    regression_delta = float(row.get("regression_delta") or 0.0)
    return {
        "will_improve_target": target_delta > 0.0,
        "will_generalize_holdout": holdout_delta > 0.0,
        "will_regress": regression_delta < 0.0 or bool(row.get("broken_regression_task_ids")),
        "will_be_accepted": bool(row.get("eligible", False)),
        "will_be_selected": bool(row.get("selected", False)),
    }


def label_summary(rows: list[Outcome]) -> list[dict[str, Any]]:
    labels = [
        "will_improve_target",
        "will_generalize_holdout",
        "will_regress",
        "will_be_accepted",
        "will_be_selected",
    ]
    row_labels = [label_targets(row) for row in rows]
    total = len(rows)
    return [
        {
            "label": label,
            "positive": sum(1 for item in row_labels if item[label]),
            "negative": sum(1 for item in row_labels if not item[label]),
            "positive_rate": (
                sum(1 for item in row_labels if item[label]) / total if total else 0.0
            ),
        }
        for label in labels
    ]


CONTEXT_FEATURE_FIELDS = [
    "target_family_count",
    "holdout_family_count",
    "regression_family_count",
    "target_regression_family_overlap_count",
    "target_regression_family_overlap_ratio",
    "protected_regression_task_count",
    "near_conflict_task_count",
    "replay_family_count",
    "replay_target_family_coverage_ratio",
    "replay_regression_family_coverage_ratio",
    "replay_quality_score_v0",
    "learning_rate_x_replay_bucket",
    "learning_rate_x_rank_bucket",
    "replay_bucket_x_rank_bucket",
    "candidate_count_in_run",
    "candidate_recipe_rank_by_prior_acceptance",
    "candidate_recipe_rank_by_prior_regression_risk",
    "candidate_recipe_rank_by_replay_count",
    "candidate_recipe_rank_by_learning_rate",
    "is_highest_prior_acceptance_candidate",
    "is_lowest_prior_regression_risk_candidate",
    "competing_candidate_recipes",
]


def task_context_features(
    eval_results: list[dict[str, Any]],
    training_examples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    training_examples = training_examples or []
    target_families = _families_for_split(eval_results, "target_eval")
    holdout_families = _families_for_split(eval_results, "holdout")
    regression_families = _families_for_split(eval_results, "regression")
    overlap = target_families.intersection(regression_families)
    replay_examples = [
        item for item in training_examples
        if str(item.get("split", "")) == "regression"
    ]
    replay_families = {
        str(item.get("family"))
        for item in replay_examples
        if item.get("family")
    }
    near_conflict_families = _near_conflict_families(eval_results, training_examples)
    replay_quality_hits = sum(
        1 for item in replay_examples
        if str(item.get("family", "")) in regression_families
        or str(item.get("family", "")) in near_conflict_families
    )
    return {
        "target_family_count": len(target_families),
        "holdout_family_count": len(holdout_families),
        "regression_family_count": len(regression_families),
        "target_regression_family_overlap_count": len(overlap),
        "target_regression_family_overlap_ratio": _ratio(len(overlap), len(target_families)),
        "protected_regression_task_count": len(replay_examples),
        "near_conflict_task_count": _near_conflict_task_count(eval_results, training_examples),
        "replay_family_count": len(replay_families),
        "replay_target_family_coverage_ratio": _ratio(
            len(replay_families.intersection(target_families)),
            len(target_families),
        ),
        "replay_regression_family_coverage_ratio": _ratio(
            len(replay_families.intersection(regression_families)),
            len(regression_families),
        ),
        "replay_quality_score_v0": _ratio(replay_quality_hits, len(replay_examples)),
    }


def grouped_task_context_features(grouped: dict[Any, list[Any]]) -> dict[str, Any]:
    eval_results: list[dict[str, Any]] = []
    training_examples: list[dict[str, Any]] = []
    for split in ("target_eval", "holdout", "regression"):
        for task in grouped.get(split, []):
            eval_results.append(_task_like_to_row(task))
    for task in grouped.get("regression", []):
        training_examples.append(_task_like_to_row(task))
    return task_context_features(eval_results, training_examples)


def replay_context_features(
    target_families: set[str],
    regression_families: set[str],
    training_examples: list[dict[str, Any]],
) -> dict[str, Any]:
    replay_examples = [
        item for item in training_examples
        if str(item.get("split", "")) == "regression"
    ]
    replay_families = {
        str(item.get("family"))
        for item in replay_examples
        if item.get("family")
    }
    near_conflict_families = {
        str(item.get("family"))
        for item in training_examples
        if _is_near_conflict(item)
    }
    quality_hits = sum(
        1 for item in replay_examples
        if str(item.get("family", "")) in regression_families
        or str(item.get("family", "")) in near_conflict_families
    )
    return {
        "replay_family_count": len(replay_families),
        "replay_target_family_coverage_ratio": _ratio(
            len(replay_families.intersection(target_families)),
            len(target_families),
        ),
        "replay_regression_family_coverage_ratio": _ratio(
            len(replay_families.intersection(regression_families)),
            len(regression_families),
        ),
        "replay_quality_score_v0": _ratio(quality_hits, len(replay_examples)),
    }


def interaction_features(row: Outcome) -> dict[str, str]:
    learning_rate_bucket = str(row.get("learning_rate_bucket", "unknown") or "unknown")
    replay_bucket = str(row.get("replay_count_bucket", "unknown") or "unknown")
    rank_bucket = str(row.get("lora_rank_bucket", "unknown") or "unknown")
    return {
        "learning_rate_x_replay_bucket": f"{learning_rate_bucket}__{replay_bucket}",
        "learning_rate_x_rank_bucket": f"{learning_rate_bucket}__{rank_bucket}",
        "replay_bucket_x_rank_bucket": f"{replay_bucket}__{rank_bucket}",
    }


def add_candidate_set_features(rows: list[Outcome]) -> list[Outcome]:
    if not rows:
        return []
    enriched = [{**row, **interaction_features(row)} for row in rows]
    count = len(enriched)
    recipes = [str(row.get("candidate_recipe", "unknown") or "unknown") for row in enriched]
    prior_acceptance = _rank_by_score(
        enriched,
        lambda row: _prior_acceptance_score(str(row.get("candidate_recipe", ""))),
        reverse=True,
    )
    prior_regression_risk = _rank_by_score(
        enriched,
        lambda row: _prior_regression_risk_score(str(row.get("candidate_recipe", ""))),
        reverse=False,
    )
    replay_rank = _rank_by_score(
        enriched,
        lambda row: float(row.get("replay_examples_used") or 0.0),
        reverse=True,
    )
    learning_rate_rank = _rank_by_score(
        enriched,
        lambda row: float(row.get("learning_rate") or 0.0),
        reverse=True,
    )
    for index, row in enumerate(enriched):
        row["candidate_count_in_run"] = count
        row["candidate_recipe_rank_by_prior_acceptance"] = prior_acceptance[index]
        row["candidate_recipe_rank_by_prior_regression_risk"] = prior_regression_risk[index]
        row["candidate_recipe_rank_by_replay_count"] = replay_rank[index]
        row["candidate_recipe_rank_by_learning_rate"] = learning_rate_rank[index]
        row["is_highest_prior_acceptance_candidate"] = prior_acceptance[index] == 1
        row["is_lowest_prior_regression_risk_candidate"] = prior_regression_risk[index] == 1
        row["competing_candidate_recipes"] = sorted(
            recipe for position, recipe in enumerate(recipes) if position != index
        )
    return enriched


def add_context_and_candidate_set_features(rows: list[Outcome]) -> list[Outcome]:
    groups: dict[str, list[Outcome]] = {}
    for row in rows:
        groups.setdefault(str(row.get("run_id", "unknown") or "unknown"), []).append(row)
    enriched: list[Outcome] = []
    for run_rows in groups.values():
        enriched.extend(add_candidate_set_features(run_rows))
    return enriched


def context_feature_summary(rows: list[Outcome]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Outcome]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("candidate_recipe", "unknown") or "unknown"), []).append(row)
    return [
        {
            "candidate_recipe": recipe,
            "count": len(items),
            "avg_target_regression_family_overlap_ratio": _average(items, "target_regression_family_overlap_ratio"),
            "avg_replay_target_family_coverage_ratio": _average(items, "replay_target_family_coverage_ratio"),
            "avg_replay_regression_family_coverage_ratio": _average(items, "replay_regression_family_coverage_ratio"),
            "avg_replay_quality_score_v0": _average(items, "replay_quality_score_v0"),
            "avg_candidate_count_in_run": _average(items, "candidate_count_in_run"),
        }
        for recipe, items in sorted(grouped.items())
    ]


def _families_for_split(eval_results: list[dict[str, Any]], split: str) -> set[str]:
    return {
        str(row.get("family"))
        for row in eval_results
        if str(row.get("split", "")) == split and row.get("family")
    }


def _near_conflict_task_count(
    eval_results: list[dict[str, Any]],
    training_examples: list[dict[str, Any]],
) -> int:
    return sum(1 for row in [*eval_results, *training_examples] if _is_near_conflict(row))


def _near_conflict_families(
    eval_results: list[dict[str, Any]],
    training_examples: list[dict[str, Any]],
) -> set[str]:
    return {
        str(row.get("family"))
        for row in [*eval_results, *training_examples]
        if row.get("family") and _is_near_conflict(row)
    }


def _is_near_conflict(row: dict[str, Any]) -> bool:
    metadata = row.get("metadata", {})
    if isinstance(metadata, dict) and (
        metadata.get("near_conflict")
        or metadata.get("regression_type") in {"unchanged", "different_transform", "literal_preservation"}
        or metadata.get("stress")
    ):
        return True
    family = str(row.get("family", "")).lower()
    task_id = str(row.get("task_id", row.get("id", ""))).lower()
    text = f"{family} {task_id} {row.get('input', '')}".lower()
    markers = [
        "do_not",
        "literal",
        "remove_prefix",
        "unchanged",
        "different_transform",
        "preservation",
        "near_conflict",
    ]
    return any(marker in text for marker in markers)


def _task_like_to_row(task: Any) -> dict[str, Any]:
    if isinstance(task, dict):
        return dict(task)
    return {
        "task_id": getattr(task, "id", None),
        "family": getattr(task, "family", None),
        "split": getattr(task, "split", None),
        "input": getattr(task, "input", None),
        "expected": getattr(task, "expected", None),
        "metadata": getattr(task, "metadata", {}),
    }


def _rank_by_score(
    rows: list[Outcome],
    score_fn: Any,
    reverse: bool,
) -> list[int]:
    scored = [(index, float(score_fn(row))) for index, row in enumerate(rows)]
    ordered = sorted(scored, key=lambda item: (-item[1] if reverse else item[1], item[0]))
    ranks = [0 for _ in rows]
    for rank, (index, _score) in enumerate(ordered, start=1):
        ranks[index] = rank
    return ranks


def _prior_acceptance_score(recipe: str) -> float:
    recipe = recipe.lower()
    if "high_replay" in recipe:
        return 0.78
    if "low_replay" in recipe:
        return 0.62
    if "replay_lora" in recipe:
        return 0.72
    if "rank4" in recipe:
        return 0.60
    if "naive_lora_low_lr" in recipe:
        return 0.55
    if "naive_lora" in recipe:
        return 0.35
    return 0.50


def _prior_regression_risk_score(recipe: str) -> float:
    recipe = recipe.lower()
    if "naive_lora_high_lr" in recipe:
        return 0.85
    if "replay_lora_high_lr" in recipe:
        return 0.55
    if "low_replay" in recipe:
        return 0.45
    if "rank4" in recipe:
        return 0.40
    if "naive_lora_low_lr" in recipe:
        return 0.35
    if "naive_lora" in recipe:
        return 0.65
    if "replay_lora" in recipe:
        return 0.20
    return 0.50


def _average(rows: list[Outcome], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0
