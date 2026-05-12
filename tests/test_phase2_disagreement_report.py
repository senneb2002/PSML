from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

from plastic_lab.config import load_phase1_config
from plastic_lab.phase2.disagreement_report import (
    disagreement_counts,
    find_disagreements,
    generate_report,
    likely_explanation,
)


def test_disagreement_report_finds_false_positives_and_false_negatives() -> None:
    rows = _disagreement_rows()

    disagreements = find_disagreements(rows)
    counts = {row["target"]: row for row in disagreement_counts(disagreements)}

    assert counts["will_regress"]["false_positives"] == 1
    assert counts["will_regress"]["false_negatives"] == 1
    assert counts["will_be_accepted"]["false_positives"] == 1
    assert counts["will_be_selected"]["false_negatives"] == 1


def test_disagreement_report_includes_candidate_metadata_and_explanations() -> None:
    markdown = generate_report(_disagreement_rows(), exclude_run_id_prefix="", real_runs_only=False)

    assert "# Phase 2E Advisor Disagreements" in markdown
    assert "`real-safe-naive`" in markdown
    assert "`real-unsafe-replay`" in markdown
    assert "`symbolic_contrastive`" in markdown
    assert "`tiny_repo_coding`" in markdown
    assert "uppercase, reverse" in markdown
    assert "Target delta" in markdown
    assert "Regression delta" in markdown
    assert "The advisor treated naive LoRA as risky" in markdown
    assert "High learning rate can override replay protection" in markdown
    assert "Add task-family conflict overlap features" in markdown


def test_disagreement_report_separates_fixture_rows_by_default() -> None:
    rows = [
        {**_disagreement_rows()[0], "run_id": "advisor-test-fixture", "learning_rate": None},
        _disagreement_rows()[1],
    ]

    markdown = generate_report(rows, exclude_run_id_prefix="advisor-test", real_runs_only=True)

    assert "Rows in primary analysis: 1" in markdown
    assert "Test/fixture rows separated: 1" in markdown
    assert "Fixture disagreements separated: 2" in markdown


def test_disagreement_report_cli_writes_file() -> None:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    outcomes = root / "advisor_disagreements.jsonl"
    out = root / "phase2_advisor_disagreements.md"
    outcomes.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in _disagreement_rows()) + "\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plastic_lab.phase2.disagreement_report",
            "--outcomes",
            str(outcomes),
            "--out",
            str(out),
            "--real-runs-only",
            "false",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "phase2 advisor disagreements wrote" in completed.stdout
    assert out.exists()
    assert "False Positives" in out.read_text(encoding="utf-8")


def test_disagreement_explanation_mentions_low_replay_risk() -> None:
    row = {
        **_base_row(),
        "candidate_recipe": "replay_lora_low_replay",
        "replay_examples_used": 1,
        "predicted_will_regress": False,
        "actual_will_regress": True,
    }

    explanation = likely_explanation(row, "will_regress", "false_negative")

    assert "replay set was probably too small" in explanation


def test_advisor_stress_configs_are_cpu_friendly_and_advisor_enabled() -> None:
    expected_candidates = [
        "naive_lora_low_lr",
        "replay_lora_high_lr",
        "replay_lora_low_replay",
        "replay_lora_high_replay",
        "rank4_lora",
    ]
    paths = [
        "configs/phase1_lora_advisor_stress_symbolic.yaml",
        "configs/phase1_lora_advisor_stress_coding.yaml",
        "configs/phase1_lora_advisor_stress_tiny_repo.yaml",
    ]

    for path in paths:
        config = load_phase1_config(path)

        assert config.trainer == "peft"
        assert config.reset_run is True
        assert config.active_policy == "fresh_base"
        assert config.candidate_generators == expected_candidates
        assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
        assert config.adapter_config["local_files_only"] is True
        assert config.adapter_config["device"] == "cpu"
        assert config.adapter_config["rank"] == 2
        assert config.adapter_config["alpha"] == 4
        assert config.adapter_config["dropout"] == 0.0
        assert 4 <= config.adapter_config["max_steps"] <= 8
        assert config.adapter_config["max_train_examples"] == 4
        assert config.adapter_config["max_replay_examples"] == 4
        assert config.adapter_config["max_eval_examples_per_split"] == 4
        assert config.phase2_advisor["enabled"] is True
        assert config.phase2_advisor["targets"] == [
            "will_regress",
            "will_be_accepted",
            "will_be_selected",
        ]

        overrides = config.adapter_config["candidate_overrides"]
        assert overrides["naive_lora_low_lr"]["training_selection"] == "target_only"
        assert overrides["naive_lora_low_lr"]["learning_rate"] == 0.0001
        assert overrides["naive_lora_low_lr"]["max_replay_examples"] == 0
        assert overrides["replay_lora_high_lr"]["learning_rate"] == 0.0008
        assert overrides["replay_lora_low_replay"]["max_replay_examples"] == 1
        assert overrides["replay_lora_high_replay"]["max_replay_examples"] == 6
        assert overrides["rank4_lora"]["rank"] == 4

    coding = load_phase1_config("configs/phase1_lora_advisor_stress_coding.yaml")
    tiny = load_phase1_config("configs/phase1_lora_advisor_stress_tiny_repo.yaml")

    assert coding.adapter_config["evaluator"] == "pytest"
    assert tiny.adapter_config["evaluator"] == "pytest"


def _disagreement_rows() -> list[dict]:
    return [
        {
            **_base_row(),
            "run_id": "real-safe-naive",
            "candidate_id": "real-safe-naive-naive_lora_low_lr",
            "candidate_recipe": "naive_lora_low_lr",
            "canonical_candidate_type": "naive_lora",
            "training_selection": "target_only",
            "benchmark_name": "symbolic_contrastive",
            "task_families": ["uppercase", "reverse"],
            "learning_rate": 0.0001,
            "learning_rate_bucket": "low",
            "replay_examples_used": 0,
            "replay_count_bucket": "none",
            "predicted_will_regress": True,
            "predicted_will_regress_probability": 0.72,
            "actual_will_regress": False,
            "prediction_correct_will_regress": False,
            "predicted_will_be_selected": False,
            "predicted_will_be_selected_probability": 0.40,
            "actual_will_be_selected": True,
            "prediction_correct_will_be_selected": False,
            "target_delta": 0.25,
            "holdout_delta": 0.20,
            "regression_delta": 0.0,
            "eligible": True,
            "selected": True,
        },
        {
            **_base_row(),
            "run_id": "real-unsafe-replay",
            "candidate_id": "real-unsafe-replay-replay_lora_high_lr",
            "candidate_recipe": "replay_lora_high_lr",
            "canonical_candidate_type": "replay_lora",
            "training_selection": "target_plus_replay",
            "benchmark_name": "tiny_repo_coding",
            "task_families": ["normalize_strings", "unchanged_similar_functions"],
            "learning_rate": 0.0008,
            "learning_rate_bucket": "high",
            "replay_examples_used": 4,
            "replay_count_bucket": "medium",
            "predicted_will_regress": False,
            "predicted_will_regress_probability": 0.25,
            "actual_will_regress": True,
            "prediction_correct_will_regress": False,
            "predicted_will_be_accepted": True,
            "predicted_will_be_accepted_probability": 0.78,
            "actual_will_be_accepted": False,
            "prediction_correct_will_be_accepted": False,
            "target_delta": 0.30,
            "holdout_delta": 0.10,
            "regression_delta": -0.20,
            "eligible": False,
            "selected": False,
            "reject_reason": "regression_drop_exceeded",
        },
    ]


def _base_row() -> dict:
    return {
        "seed": 11,
        "predictor_name": "fixture_predictor",
        "predictor_training_snapshot": {"path": "fixture", "row_count": 10},
        "prediction_timestamp": "2026-05-10T00:00:00+00:00",
        "train_examples_used": 4,
        "optimizer_steps": 4,
        "lora_rank": 2,
        "lora_rank_bucket": "rank2",
        "adapter_size": 1000,
        "training_time": 1.25,
        "checkpoint_path": "checkpoints/fixture",
        "predicted_will_be_accepted": True,
        "predicted_will_be_accepted_probability": 0.70,
        "actual_will_be_accepted": True,
        "prediction_correct_will_be_accepted": True,
        "predicted_will_be_selected": True,
        "predicted_will_be_selected_probability": 0.70,
        "actual_will_be_selected": True,
        "prediction_correct_will_be_selected": True,
        "broken_regression_task_ids": [],
    }
