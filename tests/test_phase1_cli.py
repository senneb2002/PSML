from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

from plastic_lab.config import load_phase1_config, parse_cli_overrides
from plastic_lab.experiments.phase1_local_plasticity import run_phase1


def test_phase1_config_loading() -> None:
    config = load_phase1_config("configs/phase1_toy.yaml")

    assert config.run_id == "phase1_toy"
    assert config.task_data_path == Path("data/toy_tasks.yaml")
    assert config.adapter_config == {"offset_delta": 1, "target_family": "arithmetic"}


def test_phase1_config_override_run_seed() -> None:
    config = load_phase1_config(
        "configs/phase1_toy.yaml",
        overrides=parse_cli_overrides(["--run.seed", "3"]),
    )

    assert config.seed == 3
    assert config.run_id == "phase1_toy"


def test_phase1_config_override_run_id() -> None:
    config = load_phase1_config(
        "configs/phase1_toy.yaml",
        overrides=parse_cli_overrides(["--run.run_id", "replay_seed_3"]),
    )

    assert config.run_id == "replay_seed_3"
    assert config.seed == 7


def test_phase1_config_override_nested_training_value() -> None:
    config = load_phase1_config(
        "configs/phase1_lora_replay_fast_demo.yaml",
        overrides=parse_cli_overrides(
            [
                "--training.max_train_examples",
                "2",
                "--evaluation.max_examples_per_split",
                "1",
            ]
        ),
    )

    assert config.adapter_config["max_train_examples"] == 2
    assert config.adapter_config["max_eval_examples_per_split"] == 1


def test_phase1_config_override_fast_dev_run() -> None:
    config = load_phase1_config(
        "configs/phase3b_harder_symbolic_ranking_fast.yaml",
        overrides=parse_cli_overrides(["--run.fast_dev_run", "true"]),
    )

    assert config.fast_dev_run is True


def test_phase1_config_preserves_base_when_no_override() -> None:
    base = load_phase1_config("configs/phase1_lora_replay_fast_demo.yaml")
    no_override = load_phase1_config(
        "configs/phase1_lora_replay_fast_demo.yaml",
        overrides=parse_cli_overrides([]),
    )

    assert no_override == base


def test_phase1_end_to_end_toy_run_writes_result() -> None:
    config_path = _write_test_config(max_regression_drop=0.0)
    result = run_phase1(load_phase1_config(config_path))

    assert result["decision"] == "reject"
    assert result["old_score"] == 0.0
    assert result["new_score"] == 1.0
    assert result["regression_score"] == 0.75
    assert result["holdout_score"] == 1.0
    assert result["rollback_performed"] is True
    assert result["seed"] == 7
    assert result["run"]["seed"] == 7
    assert "total_runtime_seconds" in result
    assert "timing_summary" in result

    assert Path(result["result_path"]).exists()


def test_phase1_writes_experience_outcome_jsonl() -> None:
    config_path = _write_test_config(max_regression_drop=1.0)
    result = run_phase1(load_phase1_config(config_path))

    log_path = Path(result["experience_outcome_log_path"])
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]

    assert log_path.exists()
    assert result["experience_outcome_schema_version"] == 1
    assert any(row["record_type"] == "candidate_outcome" for row in rows)
    task_rows = [row for row in rows if row["record_type"] == "task_outcome"]
    assert task_rows
    assert {row["run_id"] for row in rows} == {"cli-test"}
    assert all("candidate_id" in row for row in rows)
    assert all("selected" in row for row in rows)
    assert all("eligible" in row for row in rows)
    assert all("input" in row for row in task_rows)
    assert all("expected_output" in row for row in task_rows)
    assert all("regression_failure" in row for row in task_rows)


def test_phase1_base_config_seed_is_recorded() -> None:
    config_path = _write_test_config(max_regression_drop=1.0)
    result = run_phase1(load_phase1_config(config_path))

    payload = json.loads(Path(result["result_path"]).read_text(encoding="utf-8"))

    assert payload["seed"] == 7
    assert payload["run"]["seed"] == 7
    assert payload["run"]["run_id"] == "cli-test"


def test_phase1_cli_command_prints_summary_and_writes_json() -> None:
    config_path = _write_test_config(max_regression_drop=1.0)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plastic_lab.experiments.phase1_local_plasticity",
            "--config",
            str(config_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "phase1" in completed.stdout
    assert "decision=accept" in completed.stdout
    payload = json.loads((config_path.parent / "results" / "phase1" / "cli-test.json").read_text())
    assert payload["decision"] == "accept"
    assert payload["active_checkpoint_id"] == "cli-test-target-only"


def test_phase1_cli_accepts_dotted_overrides() -> None:
    config_path = _write_test_config(max_regression_drop=1.0)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plastic_lab.experiments.phase1_local_plasticity",
            "--config",
            str(config_path),
            "--run.seed",
            "3",
            "--run.run_id",
            "replay_seed_3",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "run_id=replay_seed_3" in completed.stdout
    payload = json.loads((config_path.parent / "results" / "phase1" / "replay_seed_3.json").read_text())
    assert payload["run_id"] == "replay_seed_3"
    assert payload["seed"] == 3
    assert payload["run"]["seed"] == 3
    assert payload["run"]["run_id"] == "replay_seed_3"


def test_phase1_cli_run_id_override_is_recorded() -> None:
    config_path = _write_test_config(max_regression_drop=1.0)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "plastic_lab.experiments.phase1_local_plasticity",
            "--config",
            str(config_path),
            "--run.run_id",
            "override_run_id",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads((config_path.parent / "results" / "phase1" / "override_run_id.json").read_text())
    assert payload["run_id"] == "override_run_id"
    assert payload["run"]["run_id"] == "override_run_id"
    assert payload["seed"] == 7


def _write_test_config(max_regression_drop: float) -> Path:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    config_path = root / "phase1_test.yaml"
    payload = {
        "run_id": "cli-test",
        "seed": 7,
        "task_data_path": "data/toy_tasks.yaml",
        "results_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "initial_checkpoint_id": "base",
        "trainer": "fake",
        "adapter_config": {"offset_delta": 1},
        "min_target_delta": 0.2,
        "min_holdout_delta": 0.0,
        "max_regression_drop": max_regression_drop,
    }
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_path
