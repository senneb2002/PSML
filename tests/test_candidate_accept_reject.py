from __future__ import annotations

from plastic_lab.adapters import FakeAdapter
from plastic_lab.evals import aggregate_scores, evaluate_old_vs_new
from plastic_lab.model_interface import FakeModel
from plastic_lab.tasks import Task
from plastic_lab.training.fake_trainer import FakeTrainer
from plastic_lab.update_candidates import decide_candidate


def test_fake_candidate_can_be_accepted_when_regression_drop_is_allowed() -> None:
    tasks = _tasks()
    candidate = FakeTrainer("base", "candidate").train_candidate(
        FakeModel(),
        {"offset_delta": 1},
        [task for task in tasks if task.split == "train"],
    )
    new_adapter = FakeAdapter(offset=0).apply_config(candidate.adapter_config)
    aggregate = aggregate_scores(evaluate_old_vs_new(FakeModel(), FakeAdapter(), new_adapter, tasks))

    result = decide_candidate(
        candidate_id=candidate.id,
        target_delta=float(aggregate["target_eval"]["delta"]),
        holdout_delta=float(aggregate["holdout"]["delta"]),
        regression_delta=float(aggregate["regression"]["delta"]),
        min_target_delta=0.2,
        min_holdout_delta=0.0,
        max_regression_drop=1.0,
    )

    assert result.accepted is True
    assert result.reject_reason == ""


def test_fake_candidate_rejects_when_regression_drop_exceeds_threshold() -> None:
    tasks = _tasks()
    candidate = FakeTrainer("base", "candidate").train_candidate(
        FakeModel(),
        {"offset_delta": 1},
        [task for task in tasks if task.split == "train"],
    )
    new_adapter = FakeAdapter(offset=0).apply_config(candidate.adapter_config)
    aggregate = aggregate_scores(evaluate_old_vs_new(FakeModel(), FakeAdapter(), new_adapter, tasks))

    result = decide_candidate(
        candidate_id=candidate.id,
        target_delta=float(aggregate["target_eval"]["delta"]),
        holdout_delta=float(aggregate["holdout"]["delta"]),
        regression_delta=float(aggregate["regression"]["delta"]),
        min_target_delta=0.2,
        min_holdout_delta=0.0,
        max_regression_drop=0.0,
    )

    assert result.accepted is False
    assert result.reject_reason == "regression_drop_exceeded"


def _tasks() -> list[Task]:
    return [
        Task(id="train", family="arithmetic", split="train", input=1, expected=2, metadata={}),
        Task(id="target", family="arithmetic", split="target_eval", input=2, expected=3, metadata={}),
        Task(id="holdout", family="arithmetic", split="holdout", input=5, expected=6, metadata={}),
        Task(id="regression", family="arithmetic", split="regression", input=4, expected=4, metadata={}),
    ]
