from __future__ import annotations

from plastic_lab.adapters import FakeAdapter
from plastic_lab.evals import evaluate_old_vs_new
from plastic_lab.model_interface import FakeModel
from plastic_lab.tasks import Task


def test_exact_override_memorizes_without_holdout_generalization() -> None:
    tasks = [
        _task("target-string", "string_transform", "target_eval", "cat", "CAT"),
        _task("holdout-string", "string_transform", "holdout", "dog", "DOG"),
    ]
    adapter = FakeAdapter().apply_config(
        {"rules": [{"type": "exact_override", "overrides": {"target-string": "CAT"}}]}
    )

    results = _by_id(evaluate_old_vs_new(FakeModel(), FakeAdapter(), adapter, tasks))

    assert results["target-string"].improvement is True
    assert results["target-string"].new_score == 1.0
    assert results["holdout-string"].new_score == 0.0
    assert results["holdout-string"].improvement is False


def test_pattern_rule_generalizes_with_stable_regression() -> None:
    tasks = [
        _task("target-string", "string_transform", "target_eval", "cat", "CAT"),
        _task("holdout-string", "string_transform", "holdout", "dog", "DOG"),
        _task("regression-class", "classification", "regression", "great", "positive"),
    ]
    adapter = FakeAdapter().apply_config(
        {"rules": [{"type": "pattern_rule", "family": "string_transform"}]}
    )

    results = _by_id(evaluate_old_vs_new(FakeModel(), FakeAdapter(), adapter, tasks))

    assert results["target-string"].new_score == 1.0
    assert results["holdout-string"].new_score == 1.0
    assert results["regression-class"].regression_failure is False
    assert results["regression-class"].new_score == 1.0


def test_interfering_rule_improves_target_with_cross_family_regression() -> None:
    tasks = [
        _task("target-string", "string_transform", "target_eval", "cat", "CAT"),
        _task("regression-class", "classification", "regression", "great", "positive"),
    ]
    adapter = FakeAdapter().apply_config(
        {
            "rules": [
                {
                    "type": "interfering_rule",
                    "improve_family": "string_transform",
                    "damage_family": "classification",
                }
            ]
        }
    )

    results = _by_id(evaluate_old_vs_new(FakeModel(), FakeAdapter(), adapter, tasks))

    assert results["target-string"].improvement is True
    assert results["regression-class"].regression_failure is True
    assert results["regression-class"].new_output == "positive__wrong"


def test_replay_protected_rule_prevents_regression() -> None:
    tasks = [
        _task("target-string", "string_transform", "target_eval", "cat", "CAT"),
        _task("regression-class", "classification", "regression", "great", "positive"),
    ]
    adapter = FakeAdapter().apply_config(
        {
            "rules": [
                {
                    "type": "replay_protected_rule",
                    "protected_task_ids": ["regression-class"],
                },
                {
                    "type": "interfering_rule",
                    "improve_family": "string_transform",
                    "damage_family": "classification",
                },
            ]
        }
    )

    results = _by_id(evaluate_old_vs_new(FakeModel(), FakeAdapter(), adapter, tasks))

    assert results["target-string"].new_score == 1.0
    assert results["regression-class"].regression_failure is False
    assert results["regression-class"].new_output == "positive"


def test_capacity_limited_rule_causes_failures_under_pressure() -> None:
    tasks = [
        _task("target-string-1", "string_transform", "target_eval", "cat", "CAT"),
        _task("target-string-2", "string_transform", "target_eval", "dog", "DOG"),
        _task("holdout-string", "string_transform", "holdout", "owl", "OWL"),
    ]
    adapter = FakeAdapter().apply_config(
        {
            "rules": [
                {
                    "type": "capacity_limited_rule",
                    "capacity": 1,
                    "overrides": {"target-string-1": "CAT"},
                }
            ]
        }
    )

    results = _by_id(evaluate_old_vs_new(FakeModel(), FakeAdapter(), adapter, tasks))

    assert results["target-string-1"].new_score == 1.0
    assert results["target-string-2"].new_score == 0.0
    assert results["holdout-string"].new_score == 0.0


def _task(task_id: str, family: str, split: str, input_value: str, expected: str) -> Task:
    return Task(
        id=task_id,
        family=family,
        split=split,  # type: ignore[arg-type]
        input=input_value,
        expected=expected,
        metadata={},
    )


def _by_id(results):
    return {result.task_id: result for result in results}
