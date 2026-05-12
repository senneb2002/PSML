from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

from plastic_lab.phase2.dataset import load_outcomes
from plastic_lab.phase2.evaluate_predictor import classification_metrics, evaluate_baseline_predictions
from plastic_lab.phase2.predictor import feature_dict, grouped_split
from plastic_lab.phase2.train_predictor import generate_predictor_report, train_and_evaluate, write_report


def test_predictor_feature_dict_contains_required_features() -> None:
    row = _fixture_rows()[0]
    features = feature_dict(row)

    assert features["candidate_recipe"] == "naive_lora_high_lr"
    assert features["canonical_candidate_type"] == "naive_lora"
    assert features["learning_rate_bucket"] == "high"
    assert features["replay_count_bucket"] == "none"
    assert features["lora_rank_bucket"] == "rank2"
    assert features["benchmark_name"] == "coding_contrastive"
    assert features["train_examples_used"] == 4.0
    assert features["replay_examples_used"] == 0.0
    assert features["optimizer_steps"] == 4.0
    assert features["training_time"] == 5.0
    assert features["adapter_size"] == 100.0


def test_grouped_split_uses_run_id_groups() -> None:
    split = grouped_split(_fixture_rows(), group_by="run_id")

    assert split.group_by == "run_id"
    assert split.train
    assert split.test
    assert {row["run_id"] for row in split.train}.isdisjoint({row["run_id"] for row in split.test})


def test_classification_metrics_include_confusion_matrix() -> None:
    metrics = classification_metrics(
        [True, True, False, False],
        [True, False, True, False],
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["confusion_matrix"] == {"tp": 1, "tn": 1, "fp": 1, "fn": 1}


def test_predictor_train_and_evaluate_reports_metrics_and_baselines() -> None:
    result = train_and_evaluate(_fixture_rows(), "will_be_selected")

    assert result["target"] == "will_be_selected"
    assert result["predictor_name"] in {"sklearn_logistic_regression", "standard_library_prior_predictor"}
    assert result["split_group_by"] == "run_id"
    assert result["train_rows"] > 0
    assert result["test_rows"] > 0
    assert "accuracy" in result["metrics"]
    assert "confusion_matrix" in result["metrics"]
    baseline_names = {row["baseline"] for row in result["baselines"]}
    assert baseline_names == {
        "always choose replay_lora",
        "prior acceptance rate by candidate type",
        "prior acceptance rate by candidate recipe",
        "most replay examples",
    }


def test_predictor_baselines_work_for_regression_target() -> None:
    split = grouped_split(_fixture_rows(), group_by="run_id")
    baselines = evaluate_baseline_predictions(split.train, split.test, "will_regress")

    assert len(baselines) == 4
    assert all("f1" in row for row in baselines)


def test_predictor_report_contains_required_sections() -> None:
    rows = _fixture_rows()
    result = train_and_evaluate(rows, "will_be_accepted")
    markdown = generate_predictor_report(rows, result)

    assert "## Dataset" in markdown
    assert "## Predictor Metrics" in markdown
    assert "## Baseline Comparison" in markdown
    assert "## Data-Quality Warnings" in markdown
    assert "Accuracy" in markdown
    assert "Precision" in markdown
    assert "Recall" in markdown
    assert "F1" in markdown
    assert "always choose replay_lora" in markdown


def test_predictor_cli_writes_report() -> None:
    path = _write_fixture_jsonl()
    out = path.parent / "predictor.md"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plastic_lab.phase2.train_predictor",
            "--outcomes",
            str(path),
            "--target",
            "will_be_selected",
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "phase2 predictor report wrote" in completed.stdout
    assert out.exists()
    assert "Phase 2C Offline Predictor Report" in out.read_text(encoding="utf-8")


def test_predictor_write_report_and_load_fixture_jsonl() -> None:
    path = _write_fixture_jsonl()
    out = path.parent / "manual.md"
    rows = load_outcomes(path)

    written = write_report(generate_predictor_report(rows, train_and_evaluate(rows, "will_regress")), out)

    assert written == out
    assert len(rows) == len(_fixture_rows())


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
    benchmarks = ["coding_contrastive", "tiny_repo_coding", "symbolic_contrastive"]
    for index in range(6):
        benchmark = benchmarks[index % len(benchmarks)]
        run_id = f"phase2c_seed_{index + 1}"
        rows.append(
            _row(
                run_id=run_id,
                seed=index + 1,
                benchmark=benchmark,
                candidate_id=f"{run_id}-naive",
                candidate_recipe="naive_lora_high_lr",
                candidate_type="naive_lora",
                replay_examples=0,
                target_delta=1.0,
                holdout_delta=1.0,
                regression_delta=-0.25,
                eligible=False,
                selected=False,
                broken=["regression-raw-token"],
                learning_rate_bucket="high",
                training_time=5.0,
                adapter_size=100,
            )
        )
        rows.append(
            _row(
                run_id=run_id,
                seed=index + 1,
                benchmark=benchmark,
                candidate_id=f"{run_id}-replay",
                candidate_recipe="replay_lora_low_replay",
                candidate_type="replay_lora",
                replay_examples=4,
                target_delta=1.0,
                holdout_delta=1.0,
                regression_delta=0.0,
                eligible=True,
                selected=True,
                broken=[],
                learning_rate_bucket="medium",
                training_time=6.0,
                adapter_size=120,
            )
        )
    return rows


def _row(
    *,
    run_id: str,
    seed: int,
    benchmark: str,
    candidate_id: str,
    candidate_recipe: str,
    candidate_type: str,
    replay_examples: int,
    target_delta: float,
    holdout_delta: float,
    regression_delta: float,
    eligible: bool,
    selected: bool,
    broken: list[str],
    learning_rate_bucket: str,
    training_time: float,
    adapter_size: int,
) -> dict:
    return {
        "run_id": run_id,
        "seed": seed,
        "candidate_id": candidate_id,
        "canonical_candidate_type": candidate_type,
        "candidate_recipe": candidate_recipe,
        "training_selection": "target_plus_replay" if replay_examples else "target_only",
        "task_families": ["normalize_strings"],
        "task_family_counts": {"normalize_strings": 2},
        "train_examples_used": 4,
        "replay_examples_used": replay_examples,
        "optimizer_steps": 4,
        "learning_rate": 0.0002,
        "learning_rate_bucket": learning_rate_bucket,
        "replay_count_bucket": "low" if replay_examples else "none",
        "lora_rank": 2,
        "lora_rank_bucket": "rank2",
        "target_delta": target_delta,
        "holdout_delta": holdout_delta,
        "regression_delta": regression_delta,
        "eligible": eligible,
        "selected": selected,
        "decision": "selected" if selected else "rejected",
        "reject_reason": "" if eligible else "regression_drop_exceeded",
        "broken_regression_task_ids": broken,
        "checkpoint_path": f"checkpoints/{candidate_id}",
        "adapter_size": adapter_size,
        "training_time": training_time,
        "evaluator": "pytest",
        "benchmark_name": benchmark,
    }
