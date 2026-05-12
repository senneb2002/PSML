from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from plastic_lab.tasks import Task, TaskSplit


@dataclass(frozen=True)
class CandidateUpdate:
    id: str
    parent_checkpoint: str
    update_type: str
    adapter_config: dict[str, Any]
    training_examples: list[Task]
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateResult:
    candidate_id: str
    target_delta: float
    holdout_delta: float
    regression_delta: float
    accepted: bool
    reject_reason: str
    weighted_score: float = 0.0
    timed_out: bool = False


def make_candidate_update(
    candidate_id: str,
    parent_checkpoint: str,
    update_type: str,
    adapter_config: dict[str, Any],
    training_examples: list[Task],
    metadata: dict[str, Any] | None = None,
) -> CandidateUpdate:
    return CandidateUpdate(
        id=candidate_id,
        parent_checkpoint=parent_checkpoint,
        update_type=update_type,
        adapter_config=dict(adapter_config),
        training_examples=list(training_examples),
        created_at=datetime.now(timezone.utc).isoformat(),
        metadata=dict(metadata or {}),
    )


def decide_candidate(
    candidate_id: str,
    target_delta: float,
    holdout_delta: float,
    regression_delta: float,
    min_target_delta: float,
    min_holdout_delta: float,
    max_regression_drop: float,
    min_holdout_score: float | None = None,
    holdout_score: float | None = None,
    target_weight: float = 1.0,
    holdout_weight: float = 1.0,
    regression_weight: float = 1.0,
) -> CandidateResult:
    accepted = True
    reasons: list[str] = []
    if target_delta < min_target_delta:
        accepted = False
        reasons.append("target_delta_below_threshold")
    if holdout_delta < min_holdout_delta:
        accepted = False
        reasons.append("holdout_delta_below_threshold")
    if min_holdout_score is not None and holdout_score is not None and holdout_score < min_holdout_score:
        accepted = False
        reasons.append("holdout_score_below_threshold")
    if regression_delta < -max_regression_drop:
        accepted = False
        reasons.append("regression_drop_exceeded")
    weighted_score = (
        target_delta * target_weight
        + holdout_delta * holdout_weight
        + regression_delta * regression_weight
    )

    return CandidateResult(
        candidate_id=candidate_id,
        target_delta=target_delta,
        holdout_delta=holdout_delta,
        regression_delta=regression_delta,
        accepted=accepted,
        reject_reason=";".join(reasons),
        weighted_score=weighted_score,
    )


def candidate_to_json(candidate: CandidateUpdate) -> dict[str, Any]:
    payload = asdict(candidate)
    payload["training_examples"] = [asdict(task) for task in candidate.training_examples]
    return payload


class CandidateGenerator(Protocol):
    name: str

    def generate(
        self,
        run_id: str,
        parent_checkpoint: str,
        adapter_config: dict[str, Any],
        tasks_by_split: dict[TaskSplit, list[Task]],
    ) -> CandidateUpdate:
        ...


class TargetOnlyCandidateGenerator:
    name = "target_only"

    def generate(
        self,
        run_id: str,
        parent_checkpoint: str,
        adapter_config: dict[str, Any],
        tasks_by_split: dict[TaskSplit, list[Task]],
    ) -> CandidateUpdate:
        target_family = _target_family(adapter_config, tasks_by_split)
        damage_family = _first_cross_family_regression_family(tasks_by_split, target_family)
        next_config = {
            **adapter_config,
            "offset_delta": 0,
            "rules": [
                {
                    "type": "interfering_rule",
                    "improve_family": target_family,
                    "damage_family": damage_family,
                }
            ],
        }
        return make_candidate_update(
            candidate_id=f"{run_id}-target-only",
            parent_checkpoint=parent_checkpoint,
            update_type="fake_adapter",
            adapter_config=next_config,
            training_examples=tasks_by_split["train"],
            metadata={"generator": self.name, "target_family": target_family, "uses_replay": False},
        )


class TargetWithReplayCandidateGenerator:
    name = "target_with_replay"

    def generate(
        self,
        run_id: str,
        parent_checkpoint: str,
        adapter_config: dict[str, Any],
        tasks_by_split: dict[TaskSplit, list[Task]],
    ) -> CandidateUpdate:
        target_family = _target_family(adapter_config, tasks_by_split)
        next_config = {
            **adapter_config,
            "offset_delta": 0,
            "rules": [
                {"type": "pattern_rule", "family": target_family},
                {
                    "type": "replay_protected_rule",
                    "protected_task_ids": [task.id for task in tasks_by_split["regression"]],
                },
            ],
        }
        training_examples = tasks_by_split["train"] + tasks_by_split["regression"]
        return make_candidate_update(
            candidate_id=f"{run_id}-target-with-replay",
            parent_checkpoint=parent_checkpoint,
            update_type="fake_adapter",
            adapter_config=next_config,
            training_examples=training_examples,
            metadata={"generator": self.name, "target_family": target_family, "uses_replay": True},
        )


class ExactOverrideCandidateGenerator:
    name = "exact_override"

    def generate(
        self,
        run_id: str,
        parent_checkpoint: str,
        adapter_config: dict[str, Any],
        tasks_by_split: dict[TaskSplit, list[Task]],
    ) -> CandidateUpdate:
        target_family = _target_family(adapter_config, tasks_by_split)
        overrides = {
            task.id: task.expected
            for task in tasks_by_split["target_eval"]
            if task.family == target_family
        }
        return make_candidate_update(
            candidate_id=f"{run_id}-exact-override",
            parent_checkpoint=parent_checkpoint,
            update_type="fake_adapter",
            adapter_config={**adapter_config, "offset_delta": 0, "rules": [{"type": "exact_override", "overrides": overrides}]},
            training_examples=tasks_by_split["train"],
            metadata={"generator": self.name, "target_family": target_family},
        )


class NoisyPatternCandidateGenerator:
    name = "noisy_pattern"

    def generate(
        self,
        run_id: str,
        parent_checkpoint: str,
        adapter_config: dict[str, Any],
        tasks_by_split: dict[TaskSplit, list[Task]],
    ) -> CandidateUpdate:
        target_family = _target_family(adapter_config, tasks_by_split)
        fail_task_ids = [
            task.id for task in tasks_by_split["holdout"] if task.family == target_family
        ][:1]
        return make_candidate_update(
            candidate_id=f"{run_id}-noisy-pattern",
            parent_checkpoint=parent_checkpoint,
            update_type="fake_adapter",
            adapter_config={
                **adapter_config,
                "offset_delta": 0,
                "rules": [{"type": "noisy_pattern_rule", "family": target_family, "fail_task_ids": fail_task_ids}],
            },
            training_examples=tasks_by_split["train"],
            metadata={"generator": self.name, "target_family": target_family},
        )


class CapacityLimitedCandidateGenerator:
    name = "capacity_limited"

    def generate(
        self,
        run_id: str,
        parent_checkpoint: str,
        adapter_config: dict[str, Any],
        tasks_by_split: dict[TaskSplit, list[Task]],
    ) -> CandidateUpdate:
        target_family = _target_family(adapter_config, tasks_by_split)
        capacity = int(adapter_config.get("capacity", 1))
        candidates = [
            task
            for task in tasks_by_split["target_eval"] + tasks_by_split["holdout"] + tasks_by_split["regression"]
            if task.family == target_family
        ]
        overrides = {task.id: task.expected for task in candidates[:capacity]}
        return make_candidate_update(
            candidate_id=f"{run_id}-capacity-limited",
            parent_checkpoint=parent_checkpoint,
            update_type="fake_adapter",
            adapter_config={
                **adapter_config,
                "offset_delta": 0,
                "rules": [{"type": "capacity_limited_rule", "capacity": capacity, "overrides": overrides}],
            },
            training_examples=tasks_by_split["train"],
            metadata={"generator": self.name, "target_family": target_family, "capacity": capacity},
        )


def build_candidate_generators(names: list[str]) -> list[CandidateGenerator]:
    registry: dict[str, CandidateGenerator] = {
        "target_only": TargetOnlyCandidateGenerator(),
        "target_with_replay": TargetWithReplayCandidateGenerator(),
        "exact_override": ExactOverrideCandidateGenerator(),
        "noisy_pattern": NoisyPatternCandidateGenerator(),
        "capacity_limited": CapacityLimitedCandidateGenerator(),
    }
    generators: list[CandidateGenerator] = []
    for name in names:
        if name not in registry:
            raise ValueError(f"Unsupported candidate generator: {name}")
        generators.append(registry[name])
    return generators


def _target_family(adapter_config: dict[str, Any], tasks_by_split: dict[TaskSplit, list[Task]]) -> str:
    if adapter_config.get("target_family"):
        return str(adapter_config["target_family"])
    for task in tasks_by_split["train"] + tasks_by_split["target_eval"] + tasks_by_split["holdout"]:
        if task.family:
            return task.family
    return "general"


def _improve_family(tasks_by_split: dict[TaskSplit, list[Task]], family: str) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for split in ("target_eval", "holdout"):
        for task in tasks_by_split[split]:  # type: ignore[index]
            if task.family == family:
                overrides[task.id] = task.expected
    return overrides


def _first_cross_family_regression_family(
    tasks_by_split: dict[TaskSplit, list[Task]],
    target_family: str,
) -> str:
    for task in tasks_by_split["regression"]:
        if task.family != target_family:
            return task.family
    return target_family


def _harm_cross_family_regression(
    tasks_by_split: dict[TaskSplit, list[Task]],
    target_family: str,
) -> dict[str, Any]:
    return {
        task.id: _wrong_output(task.expected)
        for task in tasks_by_split["regression"]
        if task.family != target_family
    }


def _wrong_output(expected: Any) -> Any:
    if isinstance(expected, bool):
        return not expected
    if isinstance(expected, int):
        return expected + 1
    if isinstance(expected, float):
        return expected + 1.0
    if isinstance(expected, str):
        return f"{expected}__wrong"
    if isinstance(expected, dict):
        return {"wrong": expected}
    if isinstance(expected, list):
        return [*expected, "__wrong"]
    return f"wrong:{expected}"
