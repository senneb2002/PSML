from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

from plastic_lab.config import load_phase1_config
from plastic_lab.experiments.phase1_local_plasticity import run_phase1
from plastic_lab.phase2.advisor_report import (
    accuracy_by_target,
    apply_report_filters,
    binary_risk_buckets,
    calibration_buckets,
    false_positive_negative_counts,
    generate_report,
    high_mid_bucket_calibration_warnings,
    missing_candidate_recipe_count,
    normalize_advisor_rows,
    rows_with_missing_metadata,
    split_real_fixture_rows,
)


def test_phase2_advisor_annotates_phase1_candidates_without_deciding() -> None:
    snapshot_path = _write_advisor_snapshot()
    config_path = _write_phase1_advisor_config(snapshot_path)

    result = run_phase1(load_phase1_config(config_path))

    evaluations = result["candidate_evaluations"]
    assert result["decision"] == "accept"
    assert evaluations
    for item in evaluations:
        metadata = item["candidate"]["metadata"]
        assert metadata["predictor_name"]
        assert metadata["candidate_recipe"] in {"naive_lora", "replay_lora"}
        assert metadata["canonical_candidate_type"] in {"naive_lora", "replay_lora"}
        assert metadata["training_selection"] in {"target_only", "target_plus_replay"}
        assert metadata["benchmark_name"] == "toy_tasks"
        assert metadata["run_id"] == "advisor-test"
        assert metadata["seed"] == 7
        assert "learning_rate" in metadata
        assert "learning_rate_bucket" in metadata
        assert "replay_examples_used" in metadata
        assert "replay_count_bucket" in metadata
        assert "lora_rank" in metadata
        assert "lora_rank_bucket" in metadata
        assert "train_examples_used" in metadata
        assert "optimizer_steps" in metadata
        assert metadata["predictor_training_snapshot"]["path"] == str(snapshot_path)
        assert "prediction_timestamp" in metadata
        assert "predicted_will_regress" in metadata
        assert "predicted_will_regress_probability" in metadata
        assert "predicted_will_be_accepted" in metadata
        assert "predicted_will_be_accepted_probability" in metadata
        assert "predicted_will_be_selected" in metadata
        assert "predicted_will_be_selected_probability" in metadata
        assert "actual_will_regress" in metadata
        assert "actual_will_be_accepted" in metadata
        assert "actual_will_be_selected" in metadata
        assert "prediction_correct_will_regress" in metadata
        assert "prediction_correct_will_be_accepted" in metadata
        assert "prediction_correct_will_be_selected" in metadata
        assert "calibration_error" in metadata


def test_phase2_advisor_outcome_rows_include_prediction_fields() -> None:
    snapshot_path = _write_advisor_snapshot()
    config_path = _write_phase1_advisor_config(snapshot_path)

    result = run_phase1(load_phase1_config(config_path))
    rows = [
        json.loads(line)
        for line in Path(result["phase2_candidate_outcome_log_path"]).read_text(encoding="utf-8").splitlines()
        if f'"run_id": "{result["run_id"]}"' in line
    ]

    assert rows
    latest_rows = rows[-len(result["candidate_evaluations"]):]
    assert all("predicted_will_regress" in row for row in latest_rows)
    assert all("actual_will_be_selected" in row for row in latest_rows)
    assert all("prediction_correct_will_be_accepted" in row for row in latest_rows)


def test_phase2_advisor_report_summarizes_calibration() -> None:
    rows = _advisor_report_rows()

    markdown = generate_report(rows)
    accuracy = {row["target"]: row for row in accuracy_by_target(rows)}
    errors = {row["target"]: row for row in false_positive_negative_counts(rows)}
    buckets = calibration_buckets(rows)

    assert "## Prediction Accuracy By Target" in markdown
    assert "## Real Experiment Advisor Metrics" in markdown
    assert "## Test/Fixture Advisor Metrics" in markdown
    assert "### Binary Risk Buckets" in markdown
    assert "### Heuristic Score Buckets" in markdown
    assert "heuristic/prior scores" in markdown
    assert "### False Positives / False Negatives" in markdown
    assert "### Predictor Warned But Candidate Passed" in markdown
    assert "### Predictor Missed Regression" in markdown
    assert "### Benchmark-Level Accuracy" in markdown
    assert "### Recipe-Level Accuracy" in markdown
    assert accuracy["will_regress"]["accuracy"] == 0.5
    assert errors["will_regress"]["false_positives"] == 1
    assert errors["will_regress"]["false_negatives"] == 1
    assert buckets
    assert binary_risk_buckets(rows)


def test_phase2_advisor_report_excludes_advisor_test_rows_from_primary_metrics() -> None:
    rows = [
        {**_advisor_report_rows()[0], "run_id": "advisor-test-1", "learning_rate": None},
        {**_advisor_report_rows()[1], "run_id": "real-run-1", "learning_rate": 0.0002},
    ]

    normalized = normalize_advisor_rows(rows)
    real_rows, fixture_rows = split_real_fixture_rows(normalized, "advisor-test")
    filtered = apply_report_filters(real_rows, exclude_run_id_prefix="advisor-test")
    markdown = generate_report(rows, exclude_run_id_prefix="advisor-test", real_runs_only=True)

    assert len(fixture_rows) == 1
    assert len(filtered) == 1
    assert filtered[0]["run_id"] == "real-run-1"
    assert "Real experiment advisor rows in primary metrics: 1" in markdown
    assert "Test/fixture advisor rows separated: 1" in markdown


def test_phase2_advisor_report_can_filter_by_benchmark() -> None:
    rows = _advisor_report_rows()
    normalized = normalize_advisor_rows(rows)
    filtered = apply_report_filters(normalized, benchmark_filter="coding_contrastive")

    assert filtered
    assert all(row["benchmark_name"] == "coding_contrastive" for row in filtered)


def test_phase2_advisor_metadata_warnings_default_to_real_rows_only() -> None:
    rows = [
        {**_advisor_report_rows()[0], "run_id": "advisor-test", "learning_rate": None},
        {**_complete_advisor_row(_advisor_report_rows()[1]), "run_id": "real-run"},
    ]

    markdown = generate_report(rows, exclude_run_id_prefix="advisor-test", real_runs_only=True)

    assert "Rows with missing metadata: 0" in markdown
    assert "advisor-test" in markdown


def test_phase2_advisor_mid_bucket_warning_is_reported() -> None:
    rows = [
        {
            **_advisor_report_rows()[0],
            "predicted_will_regress_probability": 0.55,
            "actual_will_regress": False,
        },
        {
            **_advisor_report_rows()[1],
            "predicted_will_regress_probability": 0.55,
            "actual_will_regress": False,
        },
    ]

    warnings = high_mid_bucket_calibration_warnings(rows, threshold=0.4)
    markdown = generate_report(rows, exclude_run_id_prefix="", real_runs_only=False)

    assert warnings
    assert "0.5-0.6" in markdown


def test_phase2_advisor_report_normalizes_legacy_unknown_recipes() -> None:
    rows = [
        {
            **_advisor_report_rows()[0],
            "candidate_id": "run-target-only",
            "candidate_recipe": "",
            "canonical_candidate_type": "",
            "training_selection": "",
        },
        {
            **_advisor_report_rows()[1],
            "candidate_id": "run-target-plus-replay",
            "candidate_recipe": "target_plus_replay",
            "canonical_candidate_type": "",
            "training_selection": "",
        },
        {
            **_advisor_report_rows()[2],
            "candidate_id": "run-naive_lora_high_lr",
            "candidate_recipe": "unknown",
        },
        {
            **_advisor_report_rows()[3],
            "candidate_id": "run-replay_lora_low_replay",
            "candidate_recipe": "unknown",
        },
    ]

    normalized = normalize_advisor_rows(rows)
    markdown = generate_report(rows)

    assert [row["candidate_recipe"] for row in normalized] == [
        "naive_lora",
        "replay_lora",
        "naive_lora_high_lr",
        "replay_lora_low_replay",
    ]
    assert normalized[0]["canonical_candidate_type"] == "naive_lora"
    assert normalized[1]["canonical_candidate_type"] == "replay_lora"
    assert normalized[0]["training_selection"] == "target_only"
    assert normalized[1]["training_selection"] == "target_plus_replay"
    assert missing_candidate_recipe_count(normalized) == 0
    assert "Rows missing candidate_recipe: 0" in markdown


def test_phase2_advisor_report_flags_missing_required_metadata() -> None:
    row = {
        **_advisor_report_rows()[0],
        "candidate_recipe": "",
        "candidate_id": "no-recipe",
        "learning_rate": None,
        "optimizer_steps": None,
    }

    normalized = normalize_advisor_rows([row])
    missing = rows_with_missing_metadata(normalized)
    markdown = generate_report([row])

    assert missing
    assert "learning_rate" in missing[0]["missing_fields"]
    assert "optimizer_steps" in missing[0]["missing_fields"]
    assert "Rows with missing metadata" in markdown


def test_phase2_advisor_report_cli_writes_file() -> None:
    path = Path("test_runs") / uuid.uuid4().hex / "advisor_rows.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in _advisor_report_rows()) + "\n",
        encoding="utf-8",
    )
    out = path.parent / "advisor.md"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plastic_lab.phase2.advisor_report",
            "--outcomes",
            str(path),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "phase2 advisor calibration wrote" in completed.stdout
    assert out.exists()


def _write_phase1_advisor_config(snapshot_path: Path) -> Path:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    config_path = root / "phase1_advisor.yaml"
    payload = {
        "run_id": "advisor-test",
        "seed": 7,
        "task_data_path": "data/toy_tasks.yaml",
        "results_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "initial_checkpoint_id": "base",
        "trainer": "fake",
        "adapter_config": {"offset_delta": 1},
        "candidate_generators": ["target_only", "target_with_replay"],
        "min_target_delta": 0.2,
        "min_holdout_score": 0.0,
        "max_regression_drop": 1.0,
        "phase2_advisor": {
            "enabled": True,
            "predictor_path": str(snapshot_path),
            "targets": ["will_regress", "will_be_accepted", "will_be_selected"],
        },
    }
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_path


def _write_advisor_snapshot() -> Path:
    path = Path("test_runs") / uuid.uuid4().hex / "advisor_snapshot.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in _snapshot_rows()) + "\n",
        encoding="utf-8",
    )
    return path


def _snapshot_rows() -> list[dict]:
    return [
        {
            "run_id": "snapshot-1",
            "candidate_id": "snapshot-target-only",
            "candidate_recipe": "unknown",
            "canonical_candidate_type": "naive_lora",
            "learning_rate_bucket": "unknown",
            "replay_count_bucket": "none",
            "lora_rank_bucket": "unknown",
            "benchmark_name": "toy_tasks",
            "train_examples_used": 1,
            "replay_examples_used": 0,
            "optimizer_steps": 0,
            "training_time": 0,
            "adapter_size": 0,
            "target_delta": 1.0,
            "holdout_delta": 1.0,
            "regression_delta": -0.25,
            "eligible": False,
            "selected": False,
            "broken_regression_task_ids": ["regression-string-upper"],
        },
        {
            "run_id": "snapshot-1",
            "candidate_id": "snapshot-replay",
            "candidate_recipe": "unknown",
            "canonical_candidate_type": "replay_lora",
            "learning_rate_bucket": "unknown",
            "replay_count_bucket": "medium",
            "lora_rank_bucket": "unknown",
            "benchmark_name": "toy_tasks",
            "train_examples_used": 1,
            "replay_examples_used": 4,
            "optimizer_steps": 0,
            "training_time": 0,
            "adapter_size": 0,
            "target_delta": 1.0,
            "holdout_delta": 1.0,
            "regression_delta": 0.0,
            "eligible": True,
            "selected": True,
            "broken_regression_task_ids": [],
        },
    ]


def _advisor_report_rows() -> list[dict]:
    base = {
        "predictor_name": "fixture_predictor",
        "predictor_training_snapshot": {"path": "fixture", "row_count": 4},
        "prediction_timestamp": "2026-05-09T00:00:00+00:00",
        "predicted_will_be_accepted": True,
        "predicted_will_be_accepted_probability": 0.75,
        "actual_will_be_accepted": True,
        "prediction_correct_will_be_accepted": True,
        "predicted_will_be_selected": True,
        "predicted_will_be_selected_probability": 0.75,
        "actual_will_be_selected": True,
        "prediction_correct_will_be_selected": True,
        "benchmark_name": "tiny_repo_coding",
        "candidate_recipe": "replay_lora_low_replay",
    }
    return [
        {
            **base,
            "run_id": "r1",
            "candidate_id": "c1",
            "predicted_will_regress": True,
            "predicted_will_regress_probability": 0.8,
            "actual_will_regress": False,
            "prediction_correct_will_regress": False,
        },
        {
            **base,
            "run_id": "r2",
            "candidate_id": "c2",
            "predicted_will_regress": False,
            "predicted_will_regress_probability": 0.2,
            "actual_will_regress": True,
            "prediction_correct_will_regress": False,
            "benchmark_name": "coding_contrastive",
            "candidate_recipe": "naive_lora_high_lr",
        },
        {
            **base,
            "run_id": "r3",
            "candidate_id": "c3",
            "predicted_will_regress": False,
            "predicted_will_regress_probability": 0.1,
            "actual_will_regress": False,
            "prediction_correct_will_regress": True,
        },
        {
            **base,
            "run_id": "r4",
            "candidate_id": "c4",
            "predicted_will_regress": True,
            "predicted_will_regress_probability": 0.7,
            "actual_will_regress": True,
            "prediction_correct_will_regress": True,
            "actual_will_be_accepted": False,
            "actual_will_be_selected": False,
            "prediction_correct_will_be_accepted": False,
            "prediction_correct_will_be_selected": False,
        },
    ]


def _complete_advisor_row(row: dict) -> dict:
    return {
        **row,
        "canonical_candidate_type": row.get("canonical_candidate_type", "replay_lora"),
        "training_selection": row.get("training_selection", "target_plus_replay"),
        "seed": row.get("seed", 1),
        "learning_rate": row.get("learning_rate", 0.0002),
        "learning_rate_bucket": row.get("learning_rate_bucket", "medium"),
        "replay_examples_used": row.get("replay_examples_used", 4),
        "replay_count_bucket": row.get("replay_count_bucket", "low"),
        "lora_rank": row.get("lora_rank", 2),
        "lora_rank_bucket": row.get("lora_rank_bucket", "rank2"),
        "train_examples_used": row.get("train_examples_used", 4),
        "optimizer_steps": row.get("optimizer_steps", 4),
    }
