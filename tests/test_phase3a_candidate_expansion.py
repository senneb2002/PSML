from __future__ import annotations

import json
import uuid
from pathlib import Path

from plastic_lab.config import load_phase1_config
from plastic_lab.experiments.phase1_local_plasticity import LORA_RECIPE_BASE_TYPES, run_phase1
from plastic_lab.reports.phase3a_candidate_expansion import generate_report


PHASE3A_RECIPES = [
    "naive_lora_low_lr",
    "naive_lora_medium_lr",
    "naive_lora_high_lr",
    "replay_lora_low_replay",
    "replay_lora_medium_replay",
    "replay_lora_high_replay",
    "replay_lora_low_lr",
    "replay_lora_high_lr",
    "rank2_lora",
    "rank4_lora",
    "synthetic_replay_lora_stub",
]


def test_phase3a_candidate_recipes_are_registered() -> None:
    assert all(recipe in LORA_RECIPE_BASE_TYPES for recipe in PHASE3A_RECIPES)
    assert LORA_RECIPE_BASE_TYPES["naive_lora_medium_lr"] == "naive_lora"
    assert LORA_RECIPE_BASE_TYPES["replay_lora_medium_replay"] == "replay_lora"
    assert LORA_RECIPE_BASE_TYPES["synthetic_replay_lora_stub"] == "replay_lora"


def test_phase3a_fake_run_scores_all_candidates_and_gates_select() -> None:
    config = load_phase1_config(_write_phase3a_fake_config())

    result = run_phase1(config)

    evaluations = result["candidate_evaluations"]
    assert len(evaluations) == len(PHASE3A_RECIPES)
    assert result["decision"] in {"accept", "reject"}
    assert "phase3a_advisor_ranking" in result
    assert len(result["phase3a_advisor_ranking"]) == len(PHASE3A_RECIPES)
    assert all(_metadata(item)["advisor_rank"] for item in evaluations)
    assert all("advisor_risk_score" in _metadata(item) for item in evaluations)
    assert all("advisor_selection_score" in _metadata(item) for item in evaluations)
    assert all(_metadata(item)["advisor_pruned"] is False for item in evaluations)
    assert all(_metadata(item)["dry_run_pruning"] is False for item in evaluations)
    assert all(item["candidate_result"]["candidate_id"] for item in evaluations)
    assert any(item["selection"]["selected"] for item in evaluations) == (result["decision"] == "accept")


def test_phase3a_outcome_jsonl_includes_advisor_fields() -> None:
    config = load_phase1_config(_write_phase3a_fake_config())

    result = run_phase1(config)
    rows = [
        json.loads(line)
        for line in Path(result["phase2_candidate_outcome_log_path"]).read_text(encoding="utf-8").splitlines()
        if f'"run_id": "{result["run_id"]}"' in line
    ][-len(PHASE3A_RECIPES):]

    assert rows
    assert all("advisor_rank" in row for row in rows)
    assert all("advisor_risk_score" in row for row in rows)
    assert all("advisor_selection_score" in row for row in rows)
    assert all("recipe_family" in row for row in rows)
    assert any(row["candidate_recipe"] == "synthetic_replay_lora_stub" for row in rows)


def test_phase3a_config_uses_cpu_friendly_expansion_settings() -> None:
    config = load_phase1_config("configs/phase3a_symbolic_candidate_expansion.yaml")

    assert config.trainer == "peft"
    assert config.task_data_path.as_posix() == "data/benchmarks/symbolic_contrastive"
    assert config.candidate_generators == PHASE3A_RECIPES
    assert config.adapter_config["phase3a_candidate_expansion"] is True
    assert config.adapter_config["dry_run_pruning"] is False
    assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
    assert config.adapter_config["local_files_only"] is True
    assert config.adapter_config["device"] == "cpu"
    assert config.adapter_config["max_steps"] == 4
    assert config.adapter_config["max_train_examples"] == 4
    assert config.adapter_config["max_eval_examples_per_split"] == 4
    assert config.phase2_advisor["enabled"] is True


def test_phase3a_report_includes_rank_misses_and_warning_sections() -> None:
    markdown = generate_report(_report_fixture())

    assert "Advisor-Ranked Candidate List" in markdown
    assert "Advisor Rank Vs Actual Selection Rank" in markdown
    assert "Missed Winner Cases" in markdown
    assert "Advisor ranked `run-naive_lora_high_lr` first" in markdown
    assert "Unsafe Candidate Warnings" in markdown
    assert "Predicted Safe But Rejected" in markdown
    assert "Predicted Weak But Selected" in markdown
    assert "Regression Failures By Candidate Recipe" in markdown
    assert "Selected Vs Eligible" in markdown
    assert "Timing Summary" in markdown


def _write_phase3a_fake_config() -> Path:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    path = root / "phase3a_fake.yaml"
    payload = {
        "run": {"run_id": f"phase3a-test-{uuid.uuid4().hex}", "seed": 3, "reset_run": True},
        "checkpoint": {"active_policy": "fresh_base"},
        "task_file": "data/benchmarks/symbolic_contrastive",
        "results_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "initial_checkpoint_id": "base",
        "trainer": "fake",
        "candidate_generators": PHASE3A_RECIPES,
        "phase3a_candidate_expansion": True,
        "dry_run_pruning": False,
        "target_families": ["uppercase", "reverse", "prefix_x"],
        "rank": 2,
        "alpha": 4,
        "learning_rate": 0.0002,
        "max_train_examples": 4,
        "max_replay_examples": 4,
        "max_eval_examples_per_split": 4,
        "candidate_overrides": {
            "synthetic_replay_lora_stub": {"synthetic_replay_enabled": True, "recipe_family": "synthetic_replay_stub"}
        },
        "min_target_delta": 0.05,
        "min_holdout_score": 0.0,
        "max_regression_drop": 1.0,
        "target_weight": 1.0,
        "holdout_weight": 0.5,
        "regression_weight": 1.0,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _metadata(evaluation: dict) -> dict:
    return evaluation["candidate"]["metadata"]


def _report_fixture() -> dict:
    def candidate(candidate_id: str, recipe: str, rank: int, selected: bool, eligible: bool, weak: bool = False) -> dict:
        return {
            "candidate": {
                "id": candidate_id,
                "metadata": {
                    "candidate_recipe": recipe,
                    "advisor_rank": rank,
                    "advisor_risk_score": 0.8 if "high" in recipe else 0.2,
                    "advisor_selection_score": 0.4 if weak else 0.9,
                    "predicted_will_regress": "high" in recipe,
                    "eval_time_seconds": 0.01,
                },
            },
            "candidate_result": {
                "target_delta": 0.2,
                "holdout_delta": 0.1,
                "regression_delta": -0.2 if "high" in recipe else 0.0,
                "accepted": eligible,
                "reject_reason": "" if eligible else "regression_drop_exceeded",
            },
            "selection": {"eligible": eligible, "selected": selected, "selection_rank": 1 if selected else None},
            "eval_results": [
                {"split": "regression", "regression_failure": "high" in recipe}
            ],
        }

    return {
        "run_id": "phase3a-report-fixture",
        "decision": "accept",
        "candidate_evaluations": [
            candidate("run-naive_lora_high_lr", "naive_lora_high_lr", 1, False, False),
            candidate("run-replay_lora_low_lr", "replay_lora_low_lr", 2, True, True, weak=True),
            candidate("run-replay_lora_low_replay", "replay_lora_low_replay", 3, False, False),
        ],
    }
