from __future__ import annotations

import json
import uuid
from pathlib import Path

from plastic_lab.config import load_phase1_config
from plastic_lab.experiments.phase1_local_plasticity import run_phase1
from plastic_lab.reports.phase1_summary import generate_report


def test_fresh_run_isolation_starts_from_base_checkpoint() -> None:
    root = Path("test_runs") / uuid.uuid4().hex
    first = run_phase1(load_phase1_config(_write_config(root, reset_run=False, active_policy="latest_accepted")))
    fresh = run_phase1(load_phase1_config(_write_config(root, reset_run=True, active_policy="fresh_base")))

    assert first["decision"] == "accept"
    assert first["active_checkpoint_id"].startswith("policy-test-target-with-replay")
    assert fresh["run_mode"] == "fresh"
    assert fresh["starting_checkpoint_id"] == "base"
    assert fresh["old_score"] == 0.0
    assert fresh["new_score"] == 1.0
    assert fresh["decision"] == "accept"
    assert "Run mode: `fresh`" in generate_report(fresh)


def test_continual_mode_starts_from_latest_accepted_checkpoint() -> None:
    root = Path("test_runs") / uuid.uuid4().hex
    first = run_phase1(load_phase1_config(_write_config(root, reset_run=False, active_policy="latest_accepted")))
    continual = run_phase1(load_phase1_config(_write_config(root, reset_run=False, active_policy="latest_accepted")))

    assert first["decision"] == "accept"
    assert continual["run_mode"] == "continual"
    assert continual["starting_checkpoint_id"] == first["active_checkpoint_id"]
    assert continual["old_score"] == 1.0
    assert continual["new_score"] == 1.0
    assert continual["decision"] == "reject"
    assert continual["active_checkpoint_id"] == first["active_checkpoint_id"]
    assert "Run mode: `continual`" in generate_report(continual)


def _write_config(root: Path, reset_run: bool, active_policy: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / f"phase1_{active_policy}_{reset_run}.yaml"
    payload = {
        "run": {
            "run_id": "policy-test",
            "seed": 7,
            "reset_run": reset_run,
        },
        "checkpoint": {
            "active_policy": active_policy,
        },
        "task_data_path": "data/toy_tasks.yaml",
        "results_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "initial_checkpoint_id": "base",
        "trainer": "fake",
        "adapter_config": {"offset_delta": 1},
        "candidate_generators": ["target_only", "target_with_replay"],
        "min_target_delta": 0.2,
        "min_holdout_score": 1.0,
        "max_regression_drop": 0.0,
        "target_weight": 1.0,
        "holdout_weight": 0.5,
        "regression_weight": 1.0,
    }
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_path
