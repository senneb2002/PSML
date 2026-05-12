from __future__ import annotations

import json
import uuid
from pathlib import Path

from plastic_lab.checkpoints import load_ledger
from plastic_lab.experiments.phase1_local_plasticity import run_phase1
from plastic_lab.config import load_phase1_config
from plastic_lab.reports.phase1_summary import generate_report


def test_target_only_candidate_is_rejected() -> None:
    result = run_phase1(load_phase1_config(_write_config(["target_only"], max_regression_drop=0.0)))

    assert result["decision"] == "reject"
    assert result["candidate_checkpoint_id"].endswith("target-only")
    assert result["candidate_result"]["reject_reason"] == "regression_drop_exceeded"


def test_target_with_replay_candidate_is_accepted() -> None:
    result = run_phase1(load_phase1_config(_write_config(["target_with_replay"], max_regression_drop=0.0)))

    assert result["decision"] == "accept"
    assert result["candidate_checkpoint_id"].endswith("target-with-replay")
    assert result["candidate_result"]["regression_delta"] == 0.0


def test_if_all_candidates_regress_active_checkpoint_stays_unchanged() -> None:
    result = run_phase1(load_phase1_config(_write_config(["target_only"], max_regression_drop=0.0)))
    ledger = load_ledger(Path(result["ledger_path"]))

    assert result["decision"] == "reject"
    assert result["active_checkpoint_id"] == "base"
    assert ledger.active_checkpoint_id == "base"


def test_selected_candidate_becomes_active_checkpoint() -> None:
    result = run_phase1(
        load_phase1_config(_write_config(["target_only", "target_with_replay"], max_regression_drop=0.0))
    )

    assert result["decision"] == "accept"
    assert result["selected_candidate_id"].endswith("target-with-replay")
    assert result["active_checkpoint_id"] == result["selected_candidate_id"]
    assert len(result["candidate_evaluations"]) == 2
    by_id = {item["candidate"]["id"]: item for item in result["candidate_evaluations"]}
    assert by_id[f"{result['run_id']}-target-only"]["candidate_result"]["accepted"] is False
    assert by_id[f"{result['run_id']}-target-with-replay"]["candidate_result"]["accepted"] is True


def test_report_shows_all_candidates_not_just_winner() -> None:
    result = run_phase1(
        load_phase1_config(_write_config(["target_only", "target_with_replay"], max_regression_drop=0.0))
    )

    report = generate_report(result)

    assert "## Candidate Search" in report
    assert f"`{result['run_id']}-target-only`" in report
    assert f"`{result['run_id']}-target-with-replay`" in report
    assert "regression_drop_exceeded" in report


def test_selection_reports_tie_break_when_two_candidates_are_acceptable() -> None:
    result = run_phase1(
        load_phase1_config(_write_config(["target_with_replay", "target_with_replay"], max_regression_drop=0.0))
    )

    summaries = result["candidate_summaries"]
    assert len(summaries) == 2
    assert [item["eligible"] for item in summaries] == [True, True]
    assert [item["selected"] for item in summaries] == [True, False]
    assert [item["selection_rank"] for item in summaries] == [1, 2]
    assert summaries[0]["weighted_score"] == summaries[1]["weighted_score"]
    assert summaries[0]["selection_reason"] == (
        "selected because it was the first eligible candidate after equal weighted score"
    )

    report = generate_report(result)

    assert "Selected" in report
    assert "selected because it was the first eligible candidate after equal weighted score" in report


def _write_config(generators: list[str], max_regression_drop: float) -> Path:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    config_path = root / "phase1_selection.yaml"
    payload = {
        "run_id": "selection-test",
        "seed": 7,
        "task_data_path": "data/toy_tasks.yaml",
        "results_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "initial_checkpoint_id": "base",
        "trainer": "fake",
        "adapter_config": {"offset_delta": 1},
        "candidate_generators": generators,
        "min_target_delta": 0.2,
        "min_holdout_score": 1.0,
        "max_regression_drop": max_regression_drop,
        "target_weight": 1.0,
        "holdout_weight": 0.5,
        "regression_weight": 1.0,
    }
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_path
