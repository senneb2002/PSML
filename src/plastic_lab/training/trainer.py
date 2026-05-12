from __future__ import annotations

from typing import Any, Protocol

from plastic_lab.model_interface import Model
from plastic_lab.tasks import Task
from plastic_lab.update_candidates import CandidateUpdate


class Trainer(Protocol):
    def train_candidate(
        self,
        base_model: Model,
        adapter_config: dict[str, Any],
        examples: list[Task],
    ) -> CandidateUpdate:
        ...
