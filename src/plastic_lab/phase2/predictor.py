from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from plastic_lab.phase2.dataset import Outcome
from plastic_lab.phase2.features import CONTEXT_FEATURE_FIELDS, label_targets


PREDICTOR_TARGETS = {"will_regress", "will_be_accepted", "will_be_selected"}
FEATURE_COLUMNS = [
    "candidate_recipe",
    "canonical_candidate_type",
    "learning_rate_bucket",
    "replay_count_bucket",
    "lora_rank_bucket",
    "learning_rate_x_replay_bucket",
    "learning_rate_x_rank_bucket",
    "replay_bucket_x_rank_bucket",
    "benchmark_name",
    "evaluator",
    "target_family_count",
    "holdout_family_count",
    "regression_family_count",
    "target_regression_family_overlap_count",
    "target_regression_family_overlap_ratio",
    "protected_regression_task_count",
    "near_conflict_task_count",
    "train_examples_used",
    "replay_examples_used",
    "replay_family_count",
    "replay_target_family_coverage_ratio",
    "replay_regression_family_coverage_ratio",
    "replay_quality_score_v0",
    "optimizer_steps",
    "training_time",
    "adapter_size",
    "candidate_count_in_run",
    "candidate_recipe_rank_by_prior_acceptance",
    "candidate_recipe_rank_by_prior_regression_risk",
    "candidate_recipe_rank_by_replay_count",
    "candidate_recipe_rank_by_learning_rate",
    "is_highest_prior_acceptance_candidate",
    "is_lowest_prior_regression_risk_candidate",
    "competing_candidate_recipes",
]
FEATURE_COLUMNS = list(dict.fromkeys([*FEATURE_COLUMNS, *CONTEXT_FEATURE_FIELDS]))


@dataclass(frozen=True)
class Split:
    train: list[Outcome]
    test: list[Outcome]
    group_by: str
    warning: str


class Predictor:
    name = "recipe_prior_predictor"

    def fit(self, rows: list[Outcome], target: str) -> "Predictor":
        raise NotImplementedError

    def predict(self, rows: list[Outcome]) -> list[bool]:
        raise NotImplementedError

    def predict_proba(self, rows: list[Outcome]) -> list[float | None]:
        return [None for _ in rows]


class PriorPredictor(Predictor):
    name = "standard_library_prior_predictor"

    def __init__(self) -> None:
        self.global_rate = 0.0
        self.recipe_rates: dict[str, float] = {}
        self.type_rates: dict[str, float] = {}

    def fit(self, rows: list[Outcome], target: str) -> "PriorPredictor":
        labels = [label_targets(row)[target] for row in rows]
        self.global_rate = sum(labels) / len(labels) if labels else 0.0
        self.recipe_rates = _rates_by(rows, target, "candidate_recipe")
        self.type_rates = _rates_by(rows, target, "canonical_candidate_type")
        return self

    def predict(self, rows: list[Outcome]) -> list[bool]:
        return [probability >= 0.5 for probability in self.predict_proba(rows) if probability is not None]

    def predict_proba(self, rows: list[Outcome]) -> list[float | None]:
        predictions: list[bool] = []
        probabilities: list[float | None] = []
        for row in rows:
            recipe = str(row.get("candidate_recipe", "unknown") or "unknown")
            candidate_type = str(row.get("canonical_candidate_type", "unknown") or "unknown")
            rate = self.recipe_rates.get(recipe, self.type_rates.get(candidate_type, self.global_rate))
            predictions.append(rate >= 0.5)
            probabilities.append(rate)
        return probabilities


class SklearnPredictor(Predictor):
    name = "sklearn_logistic_regression"

    def __init__(self) -> None:
        self.pipeline: Any = None

    def fit(self, rows: list[Outcome], target: str) -> "SklearnPredictor":
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        labels = [label_targets(row)[target] for row in rows]
        if len(set(labels)) < 2:
            raise ValueError("sklearn predictor requires at least two label classes")
        self.pipeline = Pipeline(
            [
                ("features", DictVectorizer(sparse=False)),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        )
        self.pipeline.fit([feature_dict(row) for row in rows], labels)
        return self

    def predict(self, rows: list[Outcome]) -> list[bool]:
        if self.pipeline is None:
            raise ValueError("Predictor has not been fit")
        return [bool(item) for item in self.pipeline.predict([feature_dict(row) for row in rows])]

    def predict_proba(self, rows: list[Outcome]) -> list[float | None]:
        if self.pipeline is None:
            raise ValueError("Predictor has not been fit")
        model = self.pipeline.named_steps["model"]
        if not hasattr(model, "predict_proba"):
            return [None for _ in rows]
        probabilities = self.pipeline.predict_proba([feature_dict(row) for row in rows])
        classes = list(model.classes_)
        positive_index = classes.index(True) if True in classes else 1
        return [float(row[positive_index]) for row in probabilities]


def build_predictor(rows: list[Outcome], target: str) -> Predictor:
    if target not in PREDICTOR_TARGETS:
        raise ValueError(f"Unsupported predictor target: {target}")
    try:
        predictor: Predictor = SklearnPredictor().fit(rows, target)
    except Exception:
        predictor = PriorPredictor().fit(rows, target)
    return predictor


def feature_dict(row: Outcome) -> dict[str, Any]:
    features: dict[str, Any] = {}
    for key in FEATURE_COLUMNS:
        value = row.get(key)
        if key in {
            "train_examples_used",
            "replay_examples_used",
            "optimizer_steps",
            "training_time",
            "adapter_size",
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
            "candidate_count_in_run",
            "candidate_recipe_rank_by_prior_acceptance",
            "candidate_recipe_rank_by_prior_regression_risk",
            "candidate_recipe_rank_by_replay_count",
            "candidate_recipe_rank_by_learning_rate",
        }:
            features[key] = float(value or 0.0)
        elif key in {"is_highest_prior_acceptance_candidate", "is_lowest_prior_regression_risk_candidate"}:
            features[key] = bool(value)
        elif key == "competing_candidate_recipes" and isinstance(value, list):
            features[key] = ",".join(str(item) for item in value)
        else:
            features[key] = str(value or "unknown")
    return features


def grouped_split(
    rows: list[Outcome],
    group_by: str = "run_id",
    test_fraction: float = 0.3,
) -> Split:
    if not rows:
        return Split([], [], group_by, "empty dataset")
    groups = _groups(rows, group_by)
    warning = ""
    if len(groups) < 2 and group_by != "benchmark_name":
        groups = _groups(rows, "benchmark_name")
        group_by = "benchmark_name"
        warning = "fell back to benchmark_name split because run_id had fewer than two groups"
    if len(groups) < 2:
        midpoint = max(1, len(rows) // 2)
        return Split(
            train=list(rows[:midpoint]),
            test=list(rows[midpoint:] or rows[:midpoint]),
            group_by="row_fallback",
            warning="not enough groups for grouped split; used deterministic row fallback",
        )

    names = sorted(groups)
    test_count = max(1, round(len(names) * test_fraction))
    test_names = set(names[-test_count:])
    train = [row for name in names if name not in test_names for row in groups[name]]
    test = [row for name in names if name in test_names for row in groups[name]]
    if not train:
        train, test = test, train
    return Split(train=train, test=test or train, group_by=group_by, warning=warning)


def target_labels(rows: list[Outcome], target: str) -> list[bool]:
    if target not in PREDICTOR_TARGETS:
        raise ValueError(f"Unsupported predictor target: {target}")
    return [label_targets(row)[target] for row in rows]


def _groups(rows: list[Outcome], group_by: str) -> dict[str, list[Outcome]]:
    groups: dict[str, list[Outcome]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(group_by, "unknown") or "unknown")].append(row)
    return dict(groups)


def _rates_by(rows: list[Outcome], target: str, field: str) -> dict[str, float]:
    totals: dict[str, Counter[bool]] = defaultdict(Counter)
    for row in rows:
        totals[str(row.get(field, "unknown") or "unknown")][label_targets(row)[target]] += 1
    return {
        key: counts[True] / sum(counts.values())
        for key, counts in totals.items()
        if sum(counts.values())
    }
