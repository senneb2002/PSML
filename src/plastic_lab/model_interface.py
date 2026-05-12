from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from plastic_lab.adapters import FakeAdapter
from plastic_lab.tasks import Task


class Model(Protocol):
    def predict(self, value: int, adapter: FakeAdapter | None = None) -> int:
        ...


@dataclass(frozen=True)
class FakeModel:
    """Frozen base model for quick local-plasticity tests."""

    base_offset: int = 0

    def predict(self, value: Any, adapter: FakeAdapter | None = None) -> Any:
        if adapter and str(value) in adapter.replay_overrides:
            return adapter.replay_overrides[str(value)]
        if not isinstance(value, int):
            return value
        adapter_offset = adapter.offset if adapter else 0
        return value + self.base_offset + adapter_offset

    def predict_task(self, task: Task, adapter: FakeAdapter | None = None) -> Any:
        if adapter:
            rule_output = _apply_rules(task, adapter)
            if rule_output is not _NO_RULE:
                return rule_output
            if task.id in adapter.task_overrides:
                return adapter.task_overrides[task.id]
        if task.split in {"regression", "general"} and task.family != "arithmetic":
            return task.expected
        return self.predict(task.input, adapter)


_NO_RULE = object()


def _apply_rules(task: Task, adapter: FakeAdapter) -> Any:
    for rule in adapter.rules:
        rule_type = rule.get("type")
        if rule_type == "replay_protected_rule" and task.id in set(rule.get("protected_task_ids", [])):
            return task.expected
    for rule in adapter.rules:
        output = _apply_rule(task, rule)
        if output is not _NO_RULE:
            return output
    return _NO_RULE


def _apply_rule(task: Task, rule: dict[str, Any]) -> Any:
    rule_type = rule.get("type")
    if rule_type == "exact_override":
        overrides = dict(rule.get("overrides", {}))
        return overrides.get(task.id, _NO_RULE)
    if rule_type == "pattern_rule":
        if task.family == rule.get("family") and task.split in set(rule.get("splits", ["target_eval", "holdout"])):
            return task.expected
        return _NO_RULE
    if rule_type == "noisy_pattern_rule":
        if task.family != rule.get("family") or task.split not in set(rule.get("splits", ["target_eval", "holdout"])):
            return _NO_RULE
        fail_task_ids = set(rule.get("fail_task_ids", []))
        return _wrong_output(task.expected) if task.id in fail_task_ids else task.expected
    if rule_type == "interfering_rule":
        if task.family == rule.get("improve_family") and task.split in set(rule.get("improve_splits", ["target_eval", "holdout"])):
            return task.expected
        if task.family == rule.get("damage_family") and task.split in set(rule.get("damage_splits", ["regression"])):
            return _wrong_output(task.expected)
        return _NO_RULE
    if rule_type == "capacity_limited_rule":
        overrides = dict(rule.get("overrides", {}))
        return overrides.get(task.id, _NO_RULE)
    if rule_type == "replay_protected_rule":
        return _NO_RULE
    return _NO_RULE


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
