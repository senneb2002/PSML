from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

from plastic_lab.reports.phase3a_aggregate import (
    aggregate_results,
    generate_markdown,
    write_reports,
)


def test_phase3a_aggregate_filters_primary_runs_and_excludes_retries() -> None:
    metrics = aggregate_results(_fixture_results())

    assert metrics["included_run_ids"] == ["phase3a_symbolic_1", "phase3a_symbolic_2", "phase3a_symbolic_3"]
    assert metrics["duplicate_retry_rows_detected"] == 1
    assert metrics["candidate_count"] == 6
    assert metrics["primary_rows_used"] == 6
    assert metrics["retry_rows_ignored"] == 1
    assert metrics["retry_only_candidates_skipped"] == 0
    assert metrics["runs_excluded_with_reason"] == []
    assert "phase3a_symbolic_1-naive_lora_high_lr-attempt-2" in metrics["duplicate_retry_candidate_ids"]
    assert metrics["warnings"]


def test_phase3a_aggregate_can_include_retries() -> None:
    metrics = aggregate_results(_fixture_results(), include_retries=True)

    assert metrics["candidate_count"] == 6
    assert metrics["duplicate_retry_rows_detected"] == 1
    assert metrics["retry_rows_ignored"] == 1


def test_clean_row_plus_retry_row_keeps_clean_row() -> None:
    metrics = aggregate_results([
        _result(
            "phase3a_symbolic_1",
            [
                _candidate("replay_lora_low_replay", rank=1, selected=True, eligible=True),
                _candidate("replay_lora_low_replay-attempt-2", rank=9, selected=False, eligible=False),
            ],
        )
    ], primary_run_ids=["phase3a_symbolic_1"])

    selected = metrics["selected_candidate_per_run"][0]
    assert metrics["candidate_count"] == 1
    assert metrics["retry_rows_ignored"] == 1
    assert selected["selected_candidate_id"] == "phase3a_symbolic_1-replay_lora_low_replay"


def test_retry_only_row_skipped_when_include_retries_false() -> None:
    metrics = aggregate_results([
        _result("phase3a_symbolic_1", [_candidate("rank4_lora-attempt-2", rank=1, selected=True, eligible=True)])
    ], primary_run_ids=["phase3a_symbolic_1"])

    assert metrics["candidate_count"] == 0
    assert metrics["retry_only_candidates_skipped"] == 1
    assert metrics["runs_excluded_with_reason"] == [
        {"run_id": "phase3a_symbolic_1", "reason": "no_clean_primary_candidate_rows"}
    ]


def test_retry_only_row_included_when_include_retries_true() -> None:
    metrics = aggregate_results([
        _result("phase3a_symbolic_1", [_candidate("rank4_lora-attempt-3", rank=1, selected=True, eligible=True)])
    ], primary_run_ids=["phase3a_symbolic_1"], include_retries=True)

    assert metrics["candidate_count"] == 1
    assert metrics["retry_only_candidates_skipped"] == 0
    assert metrics["included_run_ids"] == ["phase3a_symbolic_1"]


def test_run_is_not_excluded_if_all_clean_primary_candidates_exist() -> None:
    metrics = aggregate_results([
        _result(
            "phase3a_symbolic_1",
            [
                _candidate("naive_lora_low_lr", rank=2, selected=False, eligible=False),
                _candidate("replay_lora_low_replay", rank=1, selected=True, eligible=True),
            ],
        )
    ], primary_run_ids=["phase3a_symbolic_1"])

    assert metrics["included_run_ids"] == ["phase3a_symbolic_1"]
    assert metrics["runs_excluded_with_reason"] == []


def test_phase3a_aggregate_computes_advisor_and_gate_metrics() -> None:
    metrics = aggregate_results(_fixture_results())

    assert metrics["advisor_top1_accuracy"] == 1 / 3
    assert metrics["advisor_top3_contains_winner_rate"] == 1.0
    assert metrics["will_regress_accuracy"] == 1.0
    assert metrics["will_be_accepted_accuracy"] == 1.0
    assert metrics["will_be_selected_accuracy"] == 1.0
    assert metrics["eligible_count"] == 3
    assert metrics["selected_count"] == 3
    assert metrics["unsafe_candidate_warning_count"] == 2
    assert len(metrics["missed_winner_cases"]) == 2


def test_phase3a_aggregate_markdown_contains_requested_sections() -> None:
    markdown = generate_markdown(aggregate_results(_fixture_results()))

    assert "Candidate Recipe Summary" in markdown
    assert "Selected Candidate Per Run" in markdown
    assert "Advisor top-1 accuracy" in markdown
    assert "Naive Vs Replay Regression Deltas" in markdown
    assert "Unsafe Candidate Warnings" in markdown
    assert "Missed Winner Cases" in markdown
    assert "Duplicate/Retry Rows" in markdown


def test_phase3a_aggregate_writes_markdown_and_json() -> None:
    root = Path("test_runs") / uuid.uuid4().hex
    markdown_path = root / "phase3a_aggregate_report.md"
    json_path = root / "phase3a_aggregate_report.json"

    written_md, written_json = write_reports(aggregate_results(_fixture_results()), markdown_path, json_path)
    payload = json.loads(written_json.read_text(encoding="utf-8"))

    assert written_md.exists()
    assert written_json.exists()
    assert payload["candidate_count"] == 6


def test_phase3a_aggregate_cli_writes_reports() -> None:
    root = Path("test_runs") / uuid.uuid4().hex
    results_dir = root / "results"
    results_dir.mkdir(parents=True)
    for result in _fixture_results():
        (results_dir / f"{result['run_id']}.json").write_text(
            json.dumps(result, indent=2) + "\n",
            encoding="utf-8",
        )
    markdown_path = root / "report.md"
    json_path = root / "report.json"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plastic_lab.reports.phase3a_aggregate",
            "--results-glob",
            str(results_dir / "*.json"),
            "--out",
            str(markdown_path),
            "--json-out",
            str(json_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "phase3a aggregate report wrote" in completed.stdout
    assert markdown_path.exists()
    assert json_path.exists()


def _fixture_results() -> list[dict]:
    return [
        _result(
            "phase3a_symbolic_1",
            [
                _candidate("naive_lora_high_lr", rank=1, selected=False, eligible=False, regress=True),
                _candidate("replay_lora_low_replay", rank=2, selected=True, eligible=True),
                _candidate("naive_lora_high_lr-attempt-2", rank=3, selected=False, eligible=False, regress=True),
            ],
        ),
        _result(
            "phase3a_symbolic_2",
            [
                _candidate("replay_lora_high_replay", rank=1, selected=True, eligible=True),
                _candidate("naive_lora_low_lr", rank=2, selected=False, eligible=False, regress=True),
            ],
        ),
        _result(
            "phase3a_symbolic_3",
            [
                _candidate("naive_lora_low_lr", rank=1, selected=False, eligible=False),
                _candidate("rank4_lora", rank=2, selected=True, eligible=True),
            ],
        ),
        _result(
            "not_primary",
            [_candidate("replay_lora_low_lr", rank=1, selected=True, eligible=True)],
        ),
    ]


def _result(run_id: str, candidates: list[dict]) -> dict:
    return {
        "run_id": run_id,
        "candidate_evaluations": [
            _evaluation(run_id, candidate)
            for candidate in candidates
        ],
    }


def _evaluation(run_id: str, candidate: dict) -> dict:
    candidate_id = f"{run_id}-{candidate['recipe']}"
    return {
        "candidate": {
            "id": candidate_id,
            "metadata": {
                "candidate_recipe": candidate["recipe"].replace("-attempt-2", ""),
                "canonical_candidate_type": "naive_lora" if candidate["recipe"].startswith("naive") else "replay_lora",
                "advisor_rank": candidate["rank"],
                "advisor_risk_score": 0.8 if candidate["regress"] else 0.2,
                "advisor_selection_score": 1.0 / candidate["rank"],
                "predicted_will_regress": candidate["regress"],
                "predicted_will_be_accepted": candidate["eligible"],
                "predicted_will_be_selected": candidate["selected"],
            },
        },
        "candidate_result": {
            "target_delta": 0.2,
            "holdout_delta": 0.1,
            "regression_delta": -0.2 if candidate["regress"] else 0.0,
            "accepted": candidate["eligible"],
            "reject_reason": "regression_drop_exceeded" if candidate["regress"] else "",
        },
        "selection": {
            "eligible": candidate["eligible"],
            "selected": candidate["selected"],
            "selection_rank": 1 if candidate["selected"] else None,
        },
        "eval_results": [
            {"split": "regression", "regression_failure": candidate["regress"]}
        ],
    }


def _candidate(recipe: str, rank: int, selected: bool, eligible: bool, regress: bool = False) -> dict:
    return {
        "recipe": recipe,
        "rank": rank,
        "selected": selected,
        "eligible": eligible,
        "regress": regress,
    }
