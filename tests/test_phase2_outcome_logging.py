from __future__ import annotations

import json
import uuid
from pathlib import Path

from plastic_lab.experiments.phase1_local_plasticity import (
    append_phase2_candidate_outcomes,
    phase2_candidate_outcome_rows,
)


def test_phase2_candidate_outcome_rows_include_required_fields() -> None:
    rows = phase2_candidate_outcome_rows(_fixture_result())

    assert len(rows) == 2
    naive = rows[0]
    replay = rows[1]

    expected_naive_subset = {
        "run_id": "fixture_run",
        "seed": 11,
        "candidate_id": "fixture_run-naive_lora",
        "canonical_candidate_type": "naive_lora",
        "candidate_recipe": "naive_lora",
        "training_selection": "target_only",
        "task_families": ["math", "strings"],
        "train_examples_used": 6,
        "replay_examples_used": 0,
        "optimizer_steps": 8,
        "learning_rate": None,
        "learning_rate_bucket": "unknown",
        "replay_count_bucket": "none",
        "lora_rank": None,
        "lora_rank_bucket": "unknown",
        "target_delta": 1.0,
        "holdout_delta": 1.0,
        "regression_delta": -0.5,
        "eligible": False,
        "selected": False,
        "decision": "rejected",
        "reject_reason": "regression_drop_exceeded",
        "broken_regression_task_ids": ["regression-string-1"],
        "checkpoint_path": "checkpoints/fixture_run/naive",
        "adapter_size": 1234,
        "training_time": 12.5,
        "evaluator": "pytest",
        "benchmark_name": "tiny_repo_coding",
        "task_family_counts": {"math": 1, "strings": 2},
    }
    assert {key: naive[key] for key in expected_naive_subset} == expected_naive_subset
    assert naive["target_family_count"] == 2
    assert naive["regression_family_count"] == 1
    assert naive["target_regression_family_overlap_count"] == 1
    assert naive["protected_regression_task_count"] == 0
    assert naive["candidate_count_in_run"] == 2
    assert naive["candidate_recipe_rank_by_prior_acceptance"] == 2
    assert naive["candidate_recipe_rank_by_prior_regression_risk"] == 2
    assert naive["competing_candidate_recipes"] == ["replay_lora"]
    assert replay["canonical_candidate_type"] == "replay_lora"
    assert replay["candidate_recipe"] == "replay_lora"
    assert replay["training_selection"] == "target_plus_replay"
    assert replay["learning_rate_bucket"] == "unknown"
    assert replay["replay_count_bucket"] == "medium"
    assert replay["lora_rank"] is None
    assert replay["lora_rank_bucket"] == "unknown"
    assert replay["task_family_counts"] == {"strings": 2}
    assert replay["eligible"] is True
    assert replay["selected"] is True
    assert replay["decision"] == "selected"
    assert replay["broken_regression_task_ids"] == []


def test_phase2_candidate_outcomes_append_jsonl() -> None:
    root = Path("test_runs") / uuid.uuid4().hex
    path = root / "phase1_candidate_outcomes.jsonl"

    append_phase2_candidate_outcomes(_fixture_result(), path)
    append_phase2_candidate_outcomes(_fixture_result(run_id="fixture_run_2"), path)

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    assert len(rows) == 4
    assert [row["run_id"] for row in rows] == [
        "fixture_run",
        "fixture_run",
        "fixture_run_2",
        "fixture_run_2",
    ]


def test_phase2_candidate_outcome_rows_normalize_legacy_candidate_recipes() -> None:
    result = _fixture_result()
    result["candidate_summaries"][0]["candidate_name"] = "fixture-target-only"
    result["candidate_summaries"][0]["training_selection"] = "target_only"
    result["candidate_summaries"][1]["candidate_name"] = "fixture-target-plus-replay"
    result["candidate_summaries"][1]["training_selection"] = "target_plus_replay"
    result["candidate_evaluations"][0]["candidate"]["id"] = "fixture-target-only"
    result["candidate_evaluations"][0]["candidate"]["metadata"] = {"generator": "target_only"}
    result["candidate_evaluations"][0]["candidate"]["adapter_config"] = {"training_selection": "target_only"}
    result["candidate_evaluations"][1]["candidate"]["id"] = "fixture-target-plus-replay"
    result["candidate_evaluations"][1]["candidate"]["metadata"] = {"generator": "target_plus_replay"}
    result["candidate_evaluations"][1]["candidate"]["adapter_config"] = {"training_selection": "target_plus_replay"}

    rows = phase2_candidate_outcome_rows(result)

    assert rows[0]["candidate_recipe"] == "naive_lora"
    assert rows[0]["canonical_candidate_type"] == "naive_lora"
    assert rows[0]["training_selection"] == "target_only"
    assert rows[1]["candidate_recipe"] == "replay_lora"
    assert rows[1]["canonical_candidate_type"] == "replay_lora"
    assert rows[1]["training_selection"] == "target_plus_replay"


def _fixture_result(run_id: str = "fixture_run") -> dict:
    return {
        "run_id": run_id,
        "seed": 11,
        "benchmark_name": "tiny_repo_coding",
        "evaluator": "pytest",
        "candidate_summaries": [
            {
                "candidate_name": f"{run_id}-naive_lora",
                "training_selection": "target_only",
                "train_examples_used": 6,
                "replay_examples_used": 0,
                "optimizer_steps": 8,
                "train_runtime": 12.5,
                "adapter_size": 1234,
            },
            {
                "candidate_name": f"{run_id}-replay_lora",
                "training_selection": "target_plus_replay",
                "train_examples_used": 6,
                "replay_examples_used": 6,
                "optimizer_steps": 8,
                "train_runtime": 13.0,
                "adapter_size": 1240,
            },
        ],
        "candidate_evaluations": [
            {
                "candidate": {
                    "id": f"{run_id}-naive_lora",
                    "metadata": {},
                    "adapter_config": {"training_selection": "target_only"},
                    "training_examples": [],
                },
                "candidate_result": {
                    "target_delta": 1.0,
                    "holdout_delta": 1.0,
                    "regression_delta": -0.5,
                    "accepted": False,
                    "reject_reason": "regression_drop_exceeded",
                },
                "selection": {"eligible": False, "selected": False},
                "candidate_checkpoint_path": "checkpoints/fixture_run/naive",
                "eval_results": [
                    {
                        "task_id": "target-string-1",
                        "family": "strings",
                        "split": "target_eval",
                        "regression_failure": False,
                    },
                    {
                        "task_id": "regression-string-1",
                        "family": "strings",
                        "split": "regression",
                        "regression_failure": True,
                    },
                    {
                        "task_id": "target-math-1",
                        "family": "math",
                        "split": "target_eval",
                        "regression_failure": False,
                    },
                ],
            },
            {
                "candidate": {
                    "id": f"{run_id}-replay_lora",
                    "metadata": {},
                    "adapter_config": {"training_selection": "target_plus_replay"},
                    "training_examples": [{"split": "regression"}],
                },
                "candidate_result": {
                    "target_delta": 1.0,
                    "holdout_delta": 1.0,
                    "regression_delta": 0.0,
                    "accepted": True,
                    "reject_reason": "",
                },
                "selection": {"eligible": True, "selected": True},
                "candidate_checkpoint_path": "checkpoints/fixture_run/replay",
                "eval_results": [
                    {
                        "task_id": "target-string-1",
                        "family": "strings",
                        "split": "target_eval",
                        "regression_failure": False,
                    },
                    {
                        "task_id": "regression-string-1",
                        "family": "strings",
                        "split": "regression",
                        "regression_failure": False,
                    },
                ],
            },
        ],
    }
