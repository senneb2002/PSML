from __future__ import annotations

import uuid
from pathlib import Path

from plastic_lab.reports.phase1_compare import build_report, generate_compare_report, load_results


FIXTURES = Path("tests/fixtures/compare")
STABLE_NAME_FIXTURES = Path("tests/fixtures/compare_stable_names")
SELECTION_FIXTURES = Path("tests/fixtures/compare_selection")
ALIAS_FIXTURES = Path("tests/fixtures/compare_aliases")
LEGACY_SEED_FIXTURES = Path("tests/fixtures/compare_legacy_seed")


def test_compare_report_groups_by_candidate_and_aggregates_metrics() -> None:
    report = generate_compare_report(load_results(str(FIXTURES / "*.json")))

    assert "# Phase 1 Candidate Comparison" in report
    assert "| `naive_lora` | `naive_lora` | `compare-001`, `compare-002` | 2 | 0 | 0 | 0.000 | 0.000 | 0.900 | 0.600 | -0.750 | 0.800 | 1.000 | 0.200 | 1.000 | -1.000 | -0.500 | unknown | 11.000 | 5.500 | 100.000 | 1000.000 | 0 | regression_drop_exceeded=2 |" in report
    assert "| `replay_lora` | `replay_lora` | `compare-001`, `compare-003` | 2 | 1 | 1 | 0.500 | 0.500 | 0.700 | 0.650 | 0.000 | 0.400 | 1.000 | 0.300 | 1.000 | 0.000 | 0.000 | unknown | 25.000 | 5.500 | 100.000 | 1200.000 | 1 | timed_out=1 |" in report


def test_compare_report_includes_run_level_table() -> None:
    report = generate_compare_report(load_results(str(FIXTURES / "*.json")))

    assert "| `compare-001` | 1.000 | `replay_lora` | accept | 1.000 | 1.000 | 0.000 | `replay_lora` |" in report
    assert "| `compare-002` | 2.000 | `unknown` | reject | 0.800 | 0.200 | -1.000 | `base` |" in report
    assert "| `compare-003` | 3.000 | `unknown` | reject | 0.400 | 0.300 | 0.000 | `replay_lora` |" in report


def test_compare_report_groups_seeded_candidate_ids_by_stable_type() -> None:
    report = generate_compare_report(load_results(str(STABLE_NAME_FIXTURES / "*.json")))

    assert "| `naive_lora` | `replay_seed_1-naive_lora`, `replay_seed_2-naive_lora` | `replay_seed_1`, `replay_seed_2` | 2 | 0 |" in report
    assert "| `replay_lora` | `replay_seed_1-replay_lora`, `replay_seed_2-replay_lora` | `replay_seed_1`, `replay_seed_2` | 2 | 2 |" in report
    assert "| `replay_seed_1` | 1.000 | `replay_seed_1-replay_lora` | accept |" in report
    assert "| `replay_seed_2` | 2.000 | `replay_seed_2-replay_lora` | accept |" in report


def test_compare_report_counts_selected_separately_from_eligible() -> None:
    report = generate_compare_report(load_results(str(SELECTION_FIXTURES / "*.json")))

    assert "| `naive_lora` | `compare-selection-001-naive_lora` | `compare-selection-001` | 1 | 1 | 1 | 1.000 | 1.000 |" in report
    assert "| `replay_lora` | `compare-selection-001-replay_lora` | `compare-selection-001` | 1 | 1 | 0 | 1.000 | 0.000 |" in report


def test_compare_report_normalizes_candidate_type_aliases() -> None:
    report = generate_compare_report(load_results(str(ALIAS_FIXTURES / "*.json")))

    assert "Canonical candidate type" in report
    assert "| `target_only` |" not in report
    assert "| `target_plus_replay` |" not in report
    assert "| `naive_lora` | `alias-new-naive_lora`, `alias-old-target-only` | `alias-new`, `alias-old` | 2 | 0 | 0 |" in report
    assert "| `replay_lora` | `alias-new-replay_lora`, `alias-old-target-with-replay` | `alias-new`, `alias-old` | 2 | 2 | 2 |" in report


def test_compare_report_marks_missing_seed_as_legacy_result() -> None:
    report = generate_compare_report(load_results(str(LEGACY_SEED_FIXTURES / "*.json")))

    assert "| `legacy-no-seed` | unknown (legacy result) | `legacy-replay_lora` | accept |" in report


def test_compare_report_interpretation_mentions_safety_aggression_and_demo_scale() -> None:
    report = generate_compare_report(load_results(str(FIXTURES / "*.json")))

    assert "Safest candidate: `replay_lora`" in report
    assert "Most aggressive learner: `naive_lora`" in report
    assert "Replay LoRA is currently preferred" in report
    assert "tiny/demo data" in report


def test_compare_report_cli_builder_writes_file() -> None:
    out = Path("test_runs") / uuid.uuid4().hex / "phase1_compare.md"

    written = build_report(str(FIXTURES / "*.json"), out)

    assert written == out
    assert "# Phase 1 Candidate Comparison" in out.read_text(encoding="utf-8")
