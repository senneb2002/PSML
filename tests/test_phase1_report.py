from __future__ import annotations

import uuid
from pathlib import Path

from plastic_lab.reports.phase1_summary import build_report, generate_report, load_results, pick_latest_result


FIXTURES = Path("tests/fixtures/reports")


def test_accepted_candidate_report() -> None:
    result = load_results(str(FIXTURES / "accepted_phase1.json"))[0]

    report = generate_report(result)

    assert "| Decision | accept |" in report
    assert "## Family Results" in report
    assert "## Family/Split Results" in report
    assert "| `unknown` | target_eval |" in report
    assert "The candidate improved target behavior by 1.000." in report
    assert "The candidate generalized to holdout tasks" in report
    assert "The candidate preserved regression behavior." in report
    assert "The candidate was accepted" in report
    assert "Final active checkpoint: `phase1_accept-candidate-1`" in report


def test_rejected_candidate_report() -> None:
    result = load_results(str(FIXTURES / "rejected_phase1.json"))[0]

    report = generate_report(result)

    assert "| Decision | reject |" in report
    assert "| Regression delta | -1.000 |" in report
    assert "damaged regression behavior by 1.000" in report
    assert "rejected because regression_drop_exceeded" in report
    assert "Short reject reason: regression split failed on regression-identity-0, regression-identity-4." in report
    assert "`regression-identity-0` (regression)" in report
    assert "`regression-identity-4` (regression)" in report
    assert "`target-increment-2` (target_eval)" in report
    assert "`general-unchanged` (general)" in report
    assert "Rollback occurred: `True`" in report


def test_missing_optional_fields_handled_gracefully() -> None:
    result = load_results(str(FIXTURES / "missing_optional_phase1.json"))[0]

    report = generate_report(result)

    assert "| Holdout score | unknown |" in report
    assert "Holdout generalization could not be interpreted" in report
    assert "Candidate checkpoint path: `unknown`" in report
    assert "Phase 1 protocol worked" in report


def test_two_eligible_candidate_report_shows_selected_vs_merely_accepted() -> None:
    result = load_results(str(FIXTURES / "two_eligible_phase1.json"))[0]

    report = generate_report(result)

    assert "| `candidate-a` | target_plus_replay | 2 | 2 | unknown | unknown | unknown | unknown | unknown | 1.000 | 1.000 | 0.000 | True | 1.500 | 1 | True | accept |  | selected because it was the first eligible candidate after equal weighted score | `candidate-a` |" in report
    assert "| `candidate-b` | target_plus_replay | 2 | 2 | unknown | unknown | unknown | unknown | unknown | 1.000 | 1.000 | 0.000 | True | 1.500 | 2 | False | accept |  | eligible but not selected; lower selection rank than candidate-a | `candidate-a` |" in report


def test_multi_candidate_report_includes_candidate_specific_diagnostics() -> None:
    result = load_results(str(FIXTURES / "multi_candidate_diagnostics_phase1.json"))[0]

    report = generate_report(result)

    assert "The selected candidate improved target behavior by 1.000." in report
    assert "The selected candidate preserved regression behavior." in report
    assert "### `run-naive_lora`" in report
    assert "Role: rejected candidate diagnostics." in report
    assert "Reject split diagnosis: regression split failed on regression-do-not-uppercase-fox." in report
    assert "#### Broken Regression Tasks" in report
    assert "`regression-do-not-uppercase-fox` (regression): old=`fox`, new=`FOX`, expected=`fox`, delta=-1.000" in report
    assert "### `run-replay_lora`" in report
    assert "Role: selected candidate diagnostics." in report
    replay_section = report.split("### `run-replay_lora`", 1)[1]
    assert "No broken regression tasks were recorded." in replay_section
    assert "`target-uppercase-owl` (target_eval)" in replay_section
    assert "`holdout-uppercase-ant` (holdout)" in replay_section


def test_latest_result_prefers_timestamp_then_writes_markdown() -> None:
    latest = pick_latest_result(load_results(str(FIXTURES / "*_phase1.json")))
    out = Path("test_runs") / uuid.uuid4().hex / "phase1_latest.md"

    written = build_report(str(FIXTURES / "*_phase1.json"), out)

    assert latest["run_id"] == "phase1_reject"
    assert written == out
    assert "# Phase 1 Local Plasticity Report: phase1_reject" in out.read_text(encoding="utf-8")
