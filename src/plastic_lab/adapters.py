from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FakeAdapter:
    offset: int = 0
    replay_overrides: dict[str, Any] = field(default_factory=dict)
    task_overrides: dict[str, Any] = field(default_factory=dict)
    rules: list[dict[str, Any]] = field(default_factory=list)

    def apply_config(self, adapter_config: dict[str, Any]) -> "FakeAdapter":
        delta = int(adapter_config.get("offset_delta", 0))
        replay_overrides = {**self.replay_overrides}
        replay_overrides.update(
            {str(key): value for key, value in dict(adapter_config.get("replay_overrides", {})).items()}
        )
        task_overrides = {**self.task_overrides}
        task_overrides.update(
            {str(key): value for key, value in dict(adapter_config.get("task_overrides", {})).items()}
        )
        rules = [*self.rules, *list(adapter_config.get("rules", []))]
        return FakeAdapter(
            offset=self.offset + delta,
            replay_overrides=replay_overrides,
            task_overrides=task_overrides,
            rules=rules,
        )
