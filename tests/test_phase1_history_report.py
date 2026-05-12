from __future__ import annotations

import uuid
from pathlib import Path

from plastic_lab.reports.phase1_history import build_report, generate_history_report, load_results


FIXTURES = Path("tests/fixtures/history")


def test_history_report_lists_runs_and_core_fields() -> None:
    report = generate_history_report(load_results(str(FIXTURES / "*.json")))

    assert "| `history-001` | 2026-05-04T10:00:00" in report
    assert "| `history-002` | 2026-05-04T11:00:00" in report
    assert "| `history-003` | 2026-05-04T12:00:00" in report
    assert "| fresh | `base` | `candidate-replay` | accept |" in report
    assert "| continual | `candidate-replay` | `unknown` | reject |" in report
    assert "target_delta_below_threshold" in report


def test_history_report_timeline_sections() -> None:
    report = generate_history_report(load_results(str(FIXTURES / "*.json")))

    assert "### Accepted Updates" in report
    assert "`history-001` accepted `candidate-replay`" in report
    assert "`history-003` accepted `candidate-replay-2`" in report
    assert "### Rejected Updates" in report
    assert "`history-002` rejected `candidate-repeat`" in report
    assert "### Checkpoint Lineage" in report
    assert "`base` -> `candidate-replay` -> active `candidate-replay`" in report
    assert "`candidate-replay` -> rejected candidate -> active `candidate-replay`" in report
    assert "### Cumulative Target/Holdout/Regression Trend" in report
    assert "| 2 | `history-002` | 0.000 | 0.000 | 1.000 | -1.000 | -1.000 | 0.000 |" in report


def test_history_report_cli_builder_writes_file() -> None:
    out = Path("test_runs") / uuid.uuid4().hex / "phase1_history.md"

    written = build_report(str(FIXTURES / "*.json"), out)

    assert written == out
    assert "# Phase 1 Run History" in out.read_text(encoding="utf-8")
