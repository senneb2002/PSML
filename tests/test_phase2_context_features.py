from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

from plastic_lab.phase2.features import (
    CONTEXT_FEATURE_FIELDS,
    add_candidate_set_features,
    interaction_features,
    task_context_features,
)
from plastic_lab.phase2.backfill_features import backfill_rows
from plastic_lab.phase2.advisor_report import context_feature_coverage_warnings


def test_task_context_features_count_target_regression_family_overlap() -> None:
    features = task_context_features(
        [
            {"task_id": "target-string", "split": "target_eval", "family": "strings"},
            {"task_id": "target-math", "split": "target_eval", "family": "math"},
            {"task_id": "holdout-string", "split": "holdout", "family": "strings"},
            {"task_id": "regression-string", "split": "regression", "family": "strings"},
            {"task_id": "regression-code", "split": "regression", "family": "code"},
        ],
        [],
    )

    assert features["target_family_count"] == 2
    assert features["holdout_family_count"] == 1
    assert features["regression_family_count"] == 2
    assert features["target_regression_family_overlap_count"] == 1
    assert features["target_regression_family_overlap_ratio"] == 0.5


def test_replay_context_features_measure_family_coverage_and_quality() -> None:
    features = task_context_features(
        [
            {"task_id": "target-string", "split": "target_eval", "family": "strings"},
            {"task_id": "target-math", "split": "target_eval", "family": "math"},
            {"task_id": "regression-string", "split": "regression", "family": "strings"},
            {"task_id": "regression-code", "split": "regression", "family": "code"},
        ],
        [
            {"id": "replay-string", "split": "regression", "family": "strings"},
            {"id": "replay-code", "split": "regression", "family": "code"},
        ],
    )

    assert features["protected_regression_task_count"] == 2
    assert features["replay_family_count"] == 2
    assert features["replay_target_family_coverage_ratio"] == 0.5
    assert features["replay_regression_family_coverage_ratio"] == 1.0
    assert features["replay_quality_score_v0"] == 1.0


def test_context_features_count_near_conflict_tasks() -> None:
    features = task_context_features(
        [
            {
                "task_id": "regression-do-not-uppercase",
                "split": "regression",
                "family": "do_not_uppercase",
                "metadata": {"near_conflict": "uppercase"},
            },
            {
                "task_id": "regression-unchanged",
                "split": "regression",
                "family": "unchanged_similar_functions",
                "metadata": {"regression_type": "unchanged"},
            },
        ],
        [],
    )

    assert features["near_conflict_task_count"] == 2


def test_candidate_set_features_rank_competing_candidates() -> None:
    rows = add_candidate_set_features(
        [
            {
                "candidate_id": "run-naive_lora_low_lr",
                "candidate_recipe": "naive_lora_low_lr",
                "learning_rate": 0.0001,
                "learning_rate_bucket": "low",
                "replay_examples_used": 0,
                "replay_count_bucket": "none",
                "lora_rank_bucket": "rank2",
            },
            {
                "candidate_id": "run-replay_lora_high_replay",
                "candidate_recipe": "replay_lora_high_replay",
                "learning_rate": 0.0002,
                "learning_rate_bucket": "medium",
                "replay_examples_used": 8,
                "replay_count_bucket": "medium",
                "lora_rank_bucket": "rank2",
            },
            {
                "candidate_id": "run-naive_lora_high_lr",
                "candidate_recipe": "naive_lora_high_lr",
                "learning_rate": 0.0008,
                "learning_rate_bucket": "high",
                "replay_examples_used": 0,
                "replay_count_bucket": "none",
                "lora_rank_bucket": "rank2",
            },
        ]
    )

    low_naive, high_replay, high_naive = rows
    assert low_naive["candidate_count_in_run"] == 3
    assert high_replay["candidate_recipe_rank_by_prior_acceptance"] == 1
    assert high_replay["candidate_recipe_rank_by_replay_count"] == 1
    assert high_naive["candidate_recipe_rank_by_learning_rate"] == 1
    assert high_naive["candidate_recipe_rank_by_prior_regression_risk"] == 3
    assert high_replay["is_highest_prior_acceptance_candidate"] is True
    assert high_replay["is_lowest_prior_regression_risk_candidate"] is True
    assert high_replay["competing_candidate_recipes"] == [
        "naive_lora_high_lr",
        "naive_lora_low_lr",
    ]


def test_interaction_features_combine_buckets() -> None:
    features = interaction_features(
        {
            "learning_rate_bucket": "high",
            "replay_count_bucket": "low",
            "lora_rank_bucket": "rank4",
        }
    )

    assert features == {
        "learning_rate_x_replay_bucket": "high__low",
        "learning_rate_x_rank_bucket": "high__rank4",
        "replay_bucket_x_rank_bucket": "low__rank4",
    }


def test_backfill_populates_symbolic_contrastive_context_features() -> None:
    rows = backfill_rows(_benchmark_rows("symbolic_contrastive"))

    assert _all_context_features_present(rows)
    replay = rows[1]
    assert replay["target_family_count"] == 3
    assert replay["holdout_family_count"] == 3
    assert replay["regression_family_count"] == 6
    assert replay["near_conflict_task_count"] >= 6
    assert replay["protected_regression_task_count"] == 4
    assert replay["replay_family_count"] > 0
    assert replay["candidate_count_in_run"] == 2


def test_backfill_populates_coding_contrastive_context_features() -> None:
    rows = backfill_rows(_benchmark_rows("coding_contrastive"))

    assert _all_context_features_present(rows)
    assert rows[0]["benchmark_name"] == "coding_contrastive"
    assert rows[0]["target_family_count"] == 3
    assert rows[0]["regression_family_count"] == 3
    assert rows[0]["near_conflict_task_count"] > 0


def test_backfill_populates_tiny_repo_context_features() -> None:
    rows = backfill_rows(_benchmark_rows("tiny_repo_coding"))

    assert _all_context_features_present(rows)
    assert rows[1]["benchmark_name"] == "tiny_repo_coding"
    assert rows[1]["target_family_count"] == 3
    assert rows[1]["replay_regression_family_coverage_ratio"] > 0.0
    assert rows[1]["replay_quality_score_v0"] == 1.0


def test_advisor_coverage_warns_below_threshold_and_passes_after_backfill() -> None:
    sparse_rows = [{"run_id": "r1", "candidate_id": "c1", "predictor_name": "p"}]
    backfilled = backfill_rows(_benchmark_rows("symbolic_contrastive"))

    assert context_feature_coverage_warnings(sparse_rows)
    assert context_feature_coverage_warnings(backfilled) == []


def test_backfill_cli_writes_enriched_jsonl() -> None:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    outcomes = root / "outcomes.jsonl"
    out = root / "outcomes_backfilled.jsonl"
    outcomes.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in _benchmark_rows("tiny_repo_coding")) + "\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plastic_lab.phase2.backfill_features",
            "--outcomes",
            str(outcomes),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert "phase2 feature backfill wrote" in completed.stdout
    assert _all_context_features_present(rows)


def _benchmark_rows(benchmark: str) -> list[dict]:
    return [
        {
            "run_id": f"{benchmark}-fixture",
            "seed": 1,
            "candidate_id": f"{benchmark}-fixture-naive_lora",
            "candidate_recipe": "naive_lora",
            "canonical_candidate_type": "naive_lora",
            "training_selection": "target_only",
            "benchmark_name": benchmark,
            "evaluator": "pytest" if benchmark in {"coding_contrastive", "tiny_repo_coding"} else "normalized_exact",
            "train_examples_used": 4,
            "replay_examples_used": 0,
            "optimizer_steps": 4,
            "learning_rate": 0.0005,
            "learning_rate_bucket": "high",
            "replay_count_bucket": "none",
            "lora_rank": 2,
            "lora_rank_bucket": "rank2",
            "target_delta": 0.2,
            "holdout_delta": 0.1,
            "regression_delta": -0.1,
            "eligible": False,
            "selected": False,
            "predictor_name": "fixture",
        },
        {
            "run_id": f"{benchmark}-fixture",
            "seed": 1,
            "candidate_id": f"{benchmark}-fixture-replay_lora",
            "candidate_recipe": "replay_lora",
            "canonical_candidate_type": "replay_lora",
            "training_selection": "target_plus_replay",
            "benchmark_name": benchmark,
            "evaluator": "pytest" if benchmark in {"coding_contrastive", "tiny_repo_coding"} else "normalized_exact",
            "train_examples_used": 4,
            "replay_examples_used": 4,
            "optimizer_steps": 4,
            "learning_rate": 0.0002,
            "learning_rate_bucket": "medium",
            "replay_count_bucket": "low",
            "lora_rank": 2,
            "lora_rank_bucket": "rank2",
            "target_delta": 0.2,
            "holdout_delta": 0.1,
            "regression_delta": 0.0,
            "eligible": True,
            "selected": True,
            "predictor_name": "fixture",
        },
    ]


def _all_context_features_present(rows: list[dict]) -> bool:
    return all(field in row for row in rows for field in CONTEXT_FEATURE_FIELDS)
