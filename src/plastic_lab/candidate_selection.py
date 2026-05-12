from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from plastic_lab.adapters import FakeAdapter
from plastic_lab.evals import aggregate_scores, eval_results_to_json, evaluate_old_vs_new
from plastic_lab.model_interface import Model
from plastic_lab.tasks import Task
from plastic_lab.update_candidates import CandidateResult, CandidateUpdate, candidate_to_json, decide_candidate


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate: CandidateUpdate
    adapter: FakeAdapter
    adapter_path: Path
    eval_results: list[Any]
    aggregate: dict[str, dict[str, float | int]]
    candidate_result: CandidateResult


class CandidateSelector:
    def __init__(
        self,
        min_target_delta: float,
        max_regression_drop: float,
        min_holdout_score: float,
        target_weight: float,
        holdout_weight: float,
        regression_weight: float,
        evaluator: str = "normalized_exact",
    ) -> None:
        self.min_target_delta = min_target_delta
        self.max_regression_drop = max_regression_drop
        self.min_holdout_score = min_holdout_score
        self.target_weight = target_weight
        self.holdout_weight = holdout_weight
        self.regression_weight = regression_weight
        self.evaluator = evaluator

    def evaluate_candidate(
        self,
        model: Model,
        old_adapter: FakeAdapter,
        candidate: CandidateUpdate,
        adapter_path: Path,
        eval_tasks: list[Task],
    ) -> CandidateEvaluation:
        new_adapter = old_adapter.apply_config(candidate.adapter_config)
        eval_results = evaluate_old_vs_new(model, old_adapter, new_adapter, eval_tasks, evaluator=self.evaluator)
        aggregate = aggregate_scores(eval_results)
        target = aggregate["target_eval"]
        holdout = aggregate["holdout"]
        regression = aggregate["regression"]
        candidate_result = decide_candidate(
            candidate_id=candidate.id,
            target_delta=float(target["delta"]),
            holdout_delta=float(holdout["delta"]),
            regression_delta=float(regression["delta"]),
            min_target_delta=self.min_target_delta,
            min_holdout_delta=0.0,
            max_regression_drop=self.max_regression_drop,
            min_holdout_score=self.min_holdout_score,
            holdout_score=float(holdout["new_score"]),
            target_weight=self.target_weight,
            holdout_weight=self.holdout_weight,
            regression_weight=self.regression_weight,
        )
        if bool(candidate.metadata.get("timed_out", False)):
            reason = candidate_result.reject_reason
            candidate_result = replace(
                candidate_result,
                accepted=False,
                reject_reason=";".join(item for item in [reason, "timed_out"] if item),
                timed_out=True,
            )
        return CandidateEvaluation(
            candidate=candidate,
            adapter=new_adapter,
            adapter_path=adapter_path,
            eval_results=eval_results,
            aggregate=aggregate,
            candidate_result=candidate_result,
        )

    def select(self, evaluations: list[CandidateEvaluation]) -> CandidateEvaluation | None:
        acceptable = [item for item in evaluations if item.candidate_result.accepted]
        if not acceptable:
            return None
        return max(acceptable, key=lambda item: item.candidate_result.weighted_score)


def candidate_evaluation_to_json(evaluation: CandidateEvaluation) -> dict[str, Any]:
    return {
        "candidate": candidate_to_json(evaluation.candidate),
        "candidate_result": asdict(evaluation.candidate_result),
        "candidate_checkpoint_path": str(evaluation.adapter_path),
        "aggregate": evaluation.aggregate,
        "eval_results": eval_results_to_json(evaluation.eval_results),
    }
