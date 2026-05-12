from __future__ import annotations

from typing import Any

from plastic_lab.model_interface import Model
from plastic_lab.tasks import Task
from plastic_lab.update_candidates import CandidateUpdate, make_candidate_update


class FakeTrainer:
    def __init__(self, parent_checkpoint: str, candidate_id: str) -> None:
        self.parent_checkpoint = parent_checkpoint
        self.candidate_id = candidate_id

    def train_candidate(
        self,
        base_model: Model,
        adapter_config: dict[str, Any],
        examples: list[Task],
    ) -> CandidateUpdate:
        return make_candidate_update(
            candidate_id=self.candidate_id,
            parent_checkpoint=self.parent_checkpoint,
            update_type="fake_adapter",
            adapter_config=adapter_config,
            training_examples=examples,
            metadata={
                "trainer": "FakeTrainer",
                "note": "Deterministic fake adapter update; no model download or GPU required.",
            },
        )
