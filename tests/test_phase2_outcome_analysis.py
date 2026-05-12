from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

from plastic_lab.phase2.baselines import evaluate_baselines
from plastic_lab.phase2.dataset import candidate_type_stats, dataset_summary, load_outcomes
from plastic_lab.phase2.features import label_summary, label_targets
from plastic_lab.phase2.report import (
    benchmark_balance,
    data_quality_warnings,
    generate_report,
    suggested_next_benchmark,
    write_report,
)


def test_phase2_dataset_summary_and_candidate_stats() -> None:
    path = _write_fixture_jsonl()
    rows = load_outcomes(path)

    summary = dataset_summary(rows)
    stats = {row["candidate_type"]: row for row in candidate_type_stats(rows)}

    assert summary["candidate_outcomes"] == 4
    assert summary["benchmarks"] == ["tiny_repo_coding"]
    assert summary["candidate_types"] == ["naive_lora", "replay_lora"]
    assert summary["accepted_count"] == 2
    assert summary["rejected_count"] == 2
    assert summary["selected_count"] == 2
    assert summary["not_selected_count"] == 2
    assert stats["naive_lora"]["acceptance_rate"] == 0.0
    assert stats["naive_lora"]["average_regression_delta"] == -0.25
    assert stats["naive_lora"]["reject_reason_counts"] == {"regression_drop_exceeded": 2}
    assert stats["replay_lora"]["acceptance_rate"] == 1.0
    assert stats["replay_lora"]["selection_rate"] == 1.0


def test_phase2_label_targets_for_future_annotator() -> None:
    row = _fixture_rows()[0]

    labels = label_targets(row)
    summary = {item["label"]: item for item in label_summary(_fixture_rows())}

    assert labels == {
        "will_improve_target": True,
        "will_generalize_holdout": True,
        "will_regress": True,
        "will_be_accepted": False,
        "will_be_selected": False,
    }
    assert summary["will_regress"]["positive"] == 2
    assert summary["will_be_selected"]["positive"] == 2


def test_phase2_baselines_score_against_selected_candidate() -> None:
    results = {row["baseline"]: row for row in evaluate_baselines(_fixture_rows())}

    assert results["always choose replay_lora"]["evaluated_runs"] == 2
    assert results["always choose replay_lora"]["selection_accuracy"] == 1.0
    assert results["always choose naive_lora"]["selection_accuracy"] == 0.0
    assert results["choose candidate with most replay examples"]["selection_accuracy"] == 1.0
    assert (
        results["choose candidate with highest prior acceptance rate by candidate type"]["selection_accuracy"]
        == 1.0
    )


def test_phase2_report_contains_requested_sections() -> None:
    markdown = generate_report(_fixture_rows())

    assert "## Dataset Summary" in markdown
    assert "## Candidate-Type Stats" in markdown
    assert "## Candidate Recipe Stats" in markdown
    assert "## Diversity Group Stats" in markdown
    assert "### Learning Rate Bucket" in markdown
    assert "### Replay Count Bucket" in markdown
    assert "### LoRA Rank" in markdown
    assert "### LoRA Rank Bucket" in markdown
    assert "### Benchmark" in markdown
    assert "## Benchmark Balance" in markdown
    assert "Suggested next benchmark to run" in markdown
    assert "`naive_lora_high_lr`" in markdown
    assert "## Simple Predictive Baselines" in markdown
    assert "## Label Targets For Future Learned Annotator" in markdown
    assert "## Data-Quality Warnings" in markdown
    assert "always choose replay_lora" in markdown
    assert "`will_regress`" in markdown
    assert "too few examples" in markdown
    assert "class imbalance" in markdown


def test_phase2_report_cli_writes_markdown() -> None:
    path = _write_fixture_jsonl()
    out = path.parent / "phase2_report.md"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plastic_lab.phase2.report",
            "--outcomes",
            str(path),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "phase2 outcome analysis wrote" in completed.stdout
    assert out.exists()
    assert "Phase 2A Outcome Analysis" in out.read_text(encoding="utf-8")


def test_phase2_report_writer_uses_fixture_rows() -> None:
    out = Path("test_runs") / uuid.uuid4().hex / "report.md"

    written = write_report(generate_report(_fixture_rows()), out)

    assert written == out
    assert out.exists()


def test_phase2_data_quality_warnings_detect_leakage_and_repetition() -> None:
    warnings = data_quality_warnings(_fixture_rows())

    assert any("too few examples" in warning for warning in warnings)
    assert any("benchmark leakage" in warning for warning in warnings)
    assert any("class imbalance" in warning for warning in warnings)


def test_phase2_benchmark_balance_reports_percentages_and_suggestion() -> None:
    balance = benchmark_balance(_fixture_rows())

    assert balance == [
        {
            "benchmark": "tiny_repo_coding",
            "count": 4,
            "percentage": 1.0,
            "exceeds_50_percent": True,
        }
    ]
    assert suggested_next_benchmark(_fixture_rows()) == "symbolic_contrastive"


def _write_fixture_jsonl() -> Path:
    path = Path("test_runs") / uuid.uuid4().hex / "phase1_candidate_outcomes.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in _fixture_rows()) + "\n",
        encoding="utf-8",
    )
    return path


def _fixture_rows() -> list[dict]:
    rows: list[dict] = []
    for seed in (1, 2):
        rows.append(
            {
                "run_id": f"tiny_repo_seed_{seed}",
                "seed": seed,
                "candidate_id": f"tiny_repo_seed_{seed}-naive_lora",
                "canonical_candidate_type": "naive_lora",
                "candidate_recipe": "naive_lora_high_lr",
                "training_selection": "target_only",
                "task_families": ["normalize_strings"],
                "task_family_counts": {"normalize_strings": 2},
                "train_examples_used": 6,
                "replay_examples_used": 0,
                "optimizer_steps": 8,
                "learning_rate": 0.0008,
                "learning_rate_bucket": "high",
                "replay_count_bucket": "none",
                "lora_rank": 2,
                "lora_rank_bucket": "rank2",
                "target_delta": 1.0,
                "holdout_delta": 1.0,
                "regression_delta": -0.25,
                "eligible": False,
                "selected": False,
                "decision": "rejected",
                "reject_reason": "regression_drop_exceeded",
                "broken_regression_task_ids": ["regression-raw-token"],
                "checkpoint_path": "checkpoints/naive",
                "adapter_size": 123,
                "training_time": 10.0,
                "evaluator": "pytest",
                "benchmark_name": "tiny_repo_coding",
            }
        )
        rows.append(
            {
                "run_id": f"tiny_repo_seed_{seed}",
                "seed": seed,
                "candidate_id": f"tiny_repo_seed_{seed}-replay_lora",
                "canonical_candidate_type": "replay_lora",
                "candidate_recipe": "replay_lora_medium_replay",
                "training_selection": "target_plus_replay",
                "task_families": ["normalize_strings"],
                "task_family_counts": {"normalize_strings": 2},
                "train_examples_used": 6,
                "replay_examples_used": 6,
                "optimizer_steps": 8,
                "learning_rate": 0.0002,
                "learning_rate_bucket": "medium",
                "replay_count_bucket": "medium",
                "lora_rank": 2,
                "lora_rank_bucket": "rank2",
                "target_delta": 1.0,
                "holdout_delta": 1.0,
                "regression_delta": 0.0,
                "eligible": True,
                "selected": True,
                "decision": "selected",
                "reject_reason": "",
                "broken_regression_task_ids": [],
                "checkpoint_path": "checkpoints/replay",
                "adapter_size": 124,
                "training_time": 12.0,
                "evaluator": "pytest",
                "benchmark_name": "tiny_repo_coding",
            }
        )
    return rows
