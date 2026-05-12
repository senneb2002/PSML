from __future__ import annotations

from pathlib import Path

from plastic_lab.adapters import FakeAdapter
from plastic_lab.evals import evaluate_old_vs_new
from plastic_lab.model_interface import FakeModel
from plastic_lab.tasks import Task, load_tasks, tasks_by_split
from plastic_lab.update_candidates import TargetOnlyCandidateGenerator, TargetWithReplayCandidateGenerator


def test_family_specific_improvement() -> None:
    tasks = _family_tasks()
    grouped = tasks_by_split(tasks)
    candidate = TargetOnlyCandidateGenerator().generate(
        "family-test",
        "base",
        {"target_family": "string_transform"},
        grouped,
    )
    adapter = FakeAdapter().apply_config(candidate.adapter_config)

    results = evaluate_old_vs_new(FakeModel(), FakeAdapter(), adapter, tasks)
    improved = [result.task_id for result in results if result.family == "string_transform" and result.improvement]

    assert "target-string-uppercase" in improved


def test_cross_family_regression_detection() -> None:
    tasks = _family_tasks()
    grouped = tasks_by_split(tasks)
    candidate = TargetOnlyCandidateGenerator().generate(
        "family-test",
        "base",
        {"target_family": "string_transform"},
        grouped,
    )
    adapter = FakeAdapter().apply_config(candidate.adapter_config)

    results = evaluate_old_vs_new(FakeModel(), FakeAdapter(), adapter, tasks)
    failures = [result for result in results if result.regression_failure]

    assert [result.task_id for result in failures] == ["regression-classification-positive"]
    assert failures[0].family == "classification"


def test_holdout_generalization_within_family() -> None:
    tasks = _family_tasks()
    grouped = tasks_by_split(tasks)
    candidate = TargetWithReplayCandidateGenerator().generate(
        "family-test",
        "base",
        {"target_family": "string_transform"},
        grouped,
    )
    adapter = FakeAdapter().apply_config(candidate.adapter_config)

    results = evaluate_old_vs_new(FakeModel(), FakeAdapter(), adapter, tasks)
    holdout = next(result for result in results if result.task_id == "holdout-string-uppercase")
    regression = next(result for result in results if result.task_id == "regression-classification-positive")

    assert holdout.family == "string_transform"
    assert holdout.improvement is True
    assert holdout.new_score == 1.0
    assert regression.regression_failure is False
    assert regression.new_score == 1.0


def test_symbolic_small_benchmark_loads_split_directory() -> None:
    tasks = load_tasks("data/benchmarks/symbolic_small")
    grouped = tasks_by_split(tasks)

    assert len(grouped["train"]) == 30
    assert len(grouped["target_eval"]) == 20
    assert len(grouped["holdout"]) == 20
    assert len(grouped["regression"]) == 50
    assert {task.family for task in tasks} == {
        "string_transform",
        "classification_label",
        "simple_code_edit",
    }
    assert any(task.metadata.get("stress") == "do_not_convert_to_camel_case" for task in grouped["regression"])
    assert any(task.metadata.get("stress") == "do_not_normalize_label" for task in grouped["regression"])
    assert any(task.metadata.get("stress") == "do_not_edit" for task in grouped["regression"])


def test_symbolic_small_config_uses_local_cpu_lora_settings() -> None:
    from plastic_lab.config import load_phase1_config

    config = load_phase1_config("configs/phase1_lora_symbolic_small.yaml")

    assert config.trainer == "peft"
    assert config.task_data_path.as_posix() == "data/benchmarks/symbolic_small"
    assert config.candidate_generators == ["naive_lora", "replay_lora"]
    assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
    assert config.adapter_config["local_files_only"] is True
    assert config.adapter_config["device"] == "cpu"
    assert config.adapter_config["rank"] == 2
    assert config.adapter_config["alpha"] == 4
    assert config.adapter_config["dropout"] == 0.0
    assert config.adapter_config["max_seq_length"] == 128
    assert config.adapter_config["max_new_tokens"] == 32
    assert "max_train_examples" in config.adapter_config
    assert "max_replay_examples" in config.adapter_config
    assert "max_eval_examples_per_split" in config.adapter_config


def test_symbolic_regression_stress_config_uses_candidate_specific_budgets() -> None:
    from plastic_lab.config import load_phase1_config
    from plastic_lab.experiments import phase1_local_plasticity as experiment

    config = load_phase1_config("configs/phase1_lora_symbolic_regression_stress.yaml")
    grouped = tasks_by_split(load_tasks(config.task_data_path))

    naive = experiment._lora_candidate_config(
        config,
        grouped,
        config.run_checkpoint_dir,
        "stress-naive",
        "naive_lora",
    )
    replay = experiment._lora_candidate_config(
        config,
        grouped,
        config.run_checkpoint_dir,
        "stress-replay",
        "replay_lora",
    )

    assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
    assert config.adapter_config["device"] == "cpu"
    assert config.adapter_config["rank"] == 2
    assert config.adapter_config["alpha"] == 4
    assert config.adapter_config["dropout"] == 0.0
    assert config.adapter_config["max_steps"] == 8
    assert config.adapter_config["max_seq_length"] == 128
    assert config.adapter_config["max_new_tokens"] == 32
    assert config.max_regression_drop == 0.05
    assert naive["training_selection"] == "target_only"
    assert naive["learning_rate"] == 0.0005
    assert naive["max_train_examples"] == 12
    assert naive["max_replay_examples"] == 0
    assert replay["training_selection"] == "target_plus_replay"
    assert replay["learning_rate"] == 0.0002
    assert replay["max_train_examples"] == 12
    assert replay["max_replay_examples"] == 12


def test_symbolic_contrastive_benchmark_loads_near_conflicts() -> None:
    tasks = load_tasks("data/benchmarks/symbolic_contrastive")
    grouped = tasks_by_split(tasks)

    assert len(grouped["train"]) == 12
    assert len(grouped["target_eval"]) == 6
    assert len(grouped["holdout"]) == 6
    assert len(grouped["regression"]) == 12
    assert {task.family for task in grouped["train"]} == {"uppercase", "reverse", "prefix_x"}
    assert {task.family for task in grouped["regression"]} == {
        "do_not_uppercase",
        "literal_uppercase",
        "do_not_reverse",
        "literal_reverse",
        "do_not_prefix",
        "remove_prefix_x",
    }
    assert any(task.input == "do_not_uppercase(fox)" and task.expected == "fox" for task in grouped["regression"])
    assert any(task.input == "literal(reverse(ab))" and task.expected == "reverse(ab)" for task in grouped["regression"])
    assert any(task.input == "remove_prefix_x(x_green)" and task.expected == "green" for task in grouped["regression"])


def test_symbolic_contrastive_config_uses_multi_family_candidate_rules() -> None:
    from plastic_lab.config import load_phase1_config
    from plastic_lab.experiments import phase1_local_plasticity as experiment

    config = load_phase1_config("configs/phase1_lora_symbolic_contrastive.yaml")
    grouped = tasks_by_split(load_tasks(config.task_data_path))

    naive = experiment._lora_candidate_config(
        config,
        grouped,
        config.run_checkpoint_dir,
        "contrastive-naive",
        "naive_lora",
    )
    replay = experiment._lora_candidate_config(
        config,
        grouped,
        config.run_checkpoint_dir,
        "contrastive-replay",
        "replay_lora",
    )

    assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
    assert config.adapter_config["local_files_only"] is True
    assert config.adapter_config["device"] == "cpu"
    assert config.adapter_config["target_families"] == ["uppercase", "reverse", "prefix_x"]
    assert config.min_target_delta == 0.05
    assert config.min_holdout_score == 0.30
    assert config.max_regression_drop == 0.05
    assert naive["learning_rate"] == 0.0005
    assert naive["max_train_examples"] == 12
    assert naive["max_replay_examples"] == 0
    assert [rule["improve_family"] for rule in naive["rules"]] == ["uppercase", "reverse", "prefix_x"]
    assert [rule["damage_family"] for rule in naive["rules"]] == [
        "do_not_uppercase",
        "do_not_reverse",
        "do_not_prefix",
    ]
    assert replay["learning_rate"] == 0.0002
    assert replay["max_train_examples"] == 12
    assert replay["max_replay_examples"] == 12
    assert [rule["family"] for rule in replay["rules"] if rule["type"] == "pattern_rule"] == [
        "uppercase",
        "reverse",
        "prefix_x",
    ]


def test_coding_contrastive_benchmark_loads_code_tasks() -> None:
    tasks = load_tasks("data/benchmarks/coding_contrastive")
    grouped = tasks_by_split(tasks)

    assert len(grouped["train"]) == 12
    assert len(grouped["target_eval"]) == 6
    assert len(grouped["holdout"]) == 6
    assert len(grouped["regression"]) == 9
    assert {task.family for task in grouped["train"]} == {
        "normalize_strings",
        "validate_invoice_fields",
        "math_utility_fixes",
    }
    assert {task.family for task in grouped["regression"]} == {
        "unchanged_similar_functions",
        "different_transformation_required",
        "literal_code_format_preservation",
    }
    assert all("Instruction:" in task.input and "Function:" in task.input for task in tasks)
    assert all(str(task.expected).startswith("def ") for task in tasks)
    assert any(task.metadata.get("regression_type") == "unchanged" for task in grouped["regression"])
    assert any(task.metadata.get("regression_type") == "different_transform" for task in grouped["regression"])
    assert any(task.metadata.get("regression_type") == "literal_preservation" for task in grouped["regression"])
    for split in ("target_eval", "holdout", "regression"):
        assert all("function_name" in task.metadata for task in grouped[split])
        assert all("test_code" in task.metadata for task in grouped[split])
        assert all("timeout_seconds" in task.metadata for task in grouped[split])


def test_coding_contrastive_config_uses_cpu_lora_and_candidate_overrides() -> None:
    from plastic_lab.config import load_phase1_config
    from plastic_lab.experiments import phase1_local_plasticity as experiment

    config = load_phase1_config("configs/phase1_lora_coding_contrastive.yaml")
    grouped = tasks_by_split(load_tasks(config.task_data_path))

    naive = experiment._lora_candidate_config(
        config,
        grouped,
        config.run_checkpoint_dir,
        "coding-naive",
        "naive_lora",
    )
    replay = experiment._lora_candidate_config(
        config,
        grouped,
        config.run_checkpoint_dir,
        "coding-replay",
        "replay_lora",
    )

    assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
    assert config.adapter_config["local_files_only"] is True
    assert config.adapter_config["device"] == "cpu"
    assert config.adapter_config["rank"] == 2
    assert config.adapter_config["alpha"] == 4
    assert config.adapter_config["dropout"] == 0.0
    assert config.adapter_config["epochs"] == 1
    assert config.adapter_config["max_steps"] == 8
    assert config.adapter_config["max_seq_length"] == 192
    assert config.adapter_config["max_new_tokens"] == 96
    assert config.adapter_config["evaluator"] == "normalized_exact"
    assert config.adapter_config["target_families"] == [
        "normalize_strings",
        "validate_invoice_fields",
        "math_utility_fixes",
    ]
    assert naive["training_selection"] == "target_only"
    assert naive["learning_rate"] == 0.0005
    assert naive["max_train_examples"] == 12
    assert naive["max_replay_examples"] == 0
    assert replay["training_selection"] == "target_plus_replay"
    assert replay["learning_rate"] == 0.0002
    assert replay["max_train_examples"] == 12
    assert replay["max_replay_examples"] == 12
    assert [rule["family"] for rule in replay["rules"] if rule["type"] == "pattern_rule"] == [
        "normalize_strings",
        "validate_invoice_fields",
        "math_utility_fixes",
    ]


def test_coding_contrastive_pytest_config_uses_pytest_evaluator() -> None:
    from plastic_lab.config import load_phase1_config

    config = load_phase1_config("configs/phase1_lora_coding_contrastive_pytest.yaml")

    assert config.task_data_path.as_posix() == "data/benchmarks/coding_contrastive"
    assert config.candidate_generators == ["naive_lora", "replay_lora"]
    assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
    assert config.adapter_config["local_files_only"] is True
    assert config.adapter_config["device"] == "cpu"
    assert config.adapter_config["rank"] == 2
    assert config.adapter_config["alpha"] == 4
    assert config.adapter_config["dropout"] == 0.0
    assert config.adapter_config["epochs"] == 1
    assert config.adapter_config["max_steps"] == 8
    assert config.adapter_config["max_seq_length"] == 192
    assert config.adapter_config["max_new_tokens"] == 96
    assert config.adapter_config["evaluator"] == "pytest"


def test_tiny_repo_benchmark_files_and_tasks_exist() -> None:
    repo_root = Path("benchmarks/tiny_repo")
    assert (repo_root / "pyproject.toml").exists()
    assert (repo_root / "src/tiny_repo/string_utils.py").exists()
    assert (repo_root / "src/tiny_repo/invoice_utils.py").exists()
    assert (repo_root / "src/tiny_repo/math_utils.py").exists()
    assert (repo_root / "tests/test_string_utils.py").exists()
    assert (repo_root / "tests/test_invoice_utils.py").exists()
    assert (repo_root / "tests/test_math_utils.py").exists()

    tasks = load_tasks("data/benchmarks/tiny_repo_coding")
    grouped = tasks_by_split(tasks)

    assert len(grouped["train"]) == 9
    assert len(grouped["target_eval"]) == 6
    assert len(grouped["holdout"]) == 3
    assert len(grouped["regression"]) == 9
    assert {task.family for task in grouped["target_eval"]} == {
        "normalize_strings",
        "validate_invoice_fields",
        "math_utility_fixes",
    }
    assert {task.family for task in grouped["regression"]} == {
        "unchanged_similar_functions",
        "different_transformation_required",
        "literal_code_format_preservation",
    }
    for task in tasks:
        assert "Instruction:" in task.input
        assert "Function:" in task.input
        assert str(task.expected).startswith("def ")
        assert "function_name" in task.metadata
        assert "test_code" in task.metadata
        assert "timeout_seconds" in task.metadata


def test_tiny_repo_pytest_config_uses_requested_lora_settings() -> None:
    from plastic_lab.config import load_phase1_config

    config = load_phase1_config("configs/phase1_lora_tiny_repo_pytest.yaml")

    assert config.task_data_path.as_posix() == "data/benchmarks/tiny_repo_coding"
    assert config.candidate_generators == ["naive_lora", "replay_lora"]
    assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
    assert config.adapter_config["local_files_only"] is True
    assert config.adapter_config["device"] == "cpu"
    assert config.adapter_config["rank"] == 2
    assert config.adapter_config["alpha"] == 4
    assert config.adapter_config["dropout"] == 0.0
    assert config.adapter_config["epochs"] == 1
    assert config.adapter_config["max_steps"] == 8
    assert config.adapter_config["max_seq_length"] == 256
    assert config.adapter_config["max_new_tokens"] == 128
    assert config.adapter_config["evaluator"] == "pytest"
    assert config.adapter_config["candidate_overrides"]["naive_lora"]["training_selection"] == "target_only"
    assert config.adapter_config["candidate_overrides"]["replay_lora"]["training_selection"] == "target_plus_replay"


def test_diverse_lora_configs_use_cpu_friendly_recipe_set() -> None:
    from plastic_lab.config import load_phase1_config

    expected = [
        "naive_lora_low_lr",
        "naive_lora_high_lr",
        "replay_lora_low_replay",
        "replay_lora_high_replay",
        "replay_lora_low_lr",
        "replay_lora_high_lr",
        "rank2_lora",
        "rank4_lora",
    ]
    for path in [
        "configs/phase1_lora_symbolic_contrastive_diverse.yaml",
        "configs/phase1_lora_coding_contrastive_pytest_diverse.yaml",
        "configs/phase1_lora_tiny_repo_pytest_diverse.yaml",
    ]:
        config = load_phase1_config(path)

        assert config.trainer == "peft"
        assert config.candidate_generators == expected
        assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
        assert config.adapter_config["local_files_only"] is True
        assert config.adapter_config["device"] == "cpu"
        assert config.adapter_config["max_steps"] == 8
        assert config.adapter_config["max_train_examples"] == 8
        assert config.adapter_config["max_replay_examples"] == 8


def test_diverse_lora_recipe_configs_map_to_expected_candidate_settings() -> None:
    from plastic_lab.config import load_phase1_config
    from plastic_lab.experiments import phase1_local_plasticity as experiment

    config = load_phase1_config("configs/phase1_lora_tiny_repo_pytest_diverse.yaml")
    grouped = tasks_by_split(load_tasks(config.task_data_path))

    naive_low = experiment._lora_candidate_config(
        config,
        grouped,
        config.run_checkpoint_dir,
        "diverse-naive-low",
        "naive_lora_low_lr",
    )
    replay_low = experiment._lora_candidate_config(
        config,
        grouped,
        config.run_checkpoint_dir,
        "diverse-replay-low",
        "replay_lora_low_replay",
    )
    rank4 = experiment._lora_candidate_config(
        config,
        grouped,
        config.run_checkpoint_dir,
        "diverse-rank4",
        "rank4_lora",
    )

    assert naive_low["canonical_candidate_type"] == "naive_lora"
    assert naive_low["candidate_recipe"] == "naive_lora_low_lr"
    assert naive_low["training_selection"] == "target_only"
    assert naive_low["learning_rate"] == 0.0001
    assert naive_low["max_replay_examples"] == 0
    assert naive_low["replay_ratio"] == 0.0
    assert replay_low["canonical_candidate_type"] == "replay_lora"
    assert replay_low["candidate_recipe"] == "replay_lora_low_replay"
    assert replay_low["training_selection"] == "target_plus_replay"
    assert replay_low["max_replay_examples"] == 4
    assert rank4["rank"] == 4
    assert rank4["canonical_candidate_type"] == "replay_lora"


def test_fast_diverse_lora_configs_use_small_non_toy_cpu_settings() -> None:
    from plastic_lab.config import load_phase1_config

    expected = [
        "naive_lora_high_lr",
        "naive_lora_low_lr",
        "replay_lora_low_replay",
        "replay_lora_high_lr",
    ]
    paths = [
        "configs/phase1_lora_symbolic_contrastive_diverse_fast.yaml",
        "configs/phase1_lora_coding_contrastive_pytest_diverse_fast.yaml",
        "configs/phase1_lora_tiny_repo_pytest_diverse_fast.yaml",
    ]

    for path in paths:
        config = load_phase1_config(path)

        assert config.trainer == "peft"
        assert config.task_data_path.as_posix() != "data/toy_tasks.yaml"
        assert config.candidate_generators == expected
        assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
        assert config.adapter_config["local_files_only"] is True
        assert config.adapter_config["device"] == "cpu"
        assert config.adapter_config["max_steps"] == 4
        assert config.adapter_config["max_train_examples"] == 4
        assert config.adapter_config["max_replay_examples"] == 4
        assert config.adapter_config["max_eval_examples_per_split"] == 4

    coding = load_phase1_config("configs/phase1_lora_coding_contrastive_pytest_diverse_fast.yaml")
    tiny = load_phase1_config("configs/phase1_lora_tiny_repo_pytest_diverse_fast.yaml")

    assert coding.adapter_config["evaluator"] == "pytest"
    assert tiny.adapter_config["evaluator"] == "pytest"


def _family_tasks() -> list[Task]:
    return [
        Task(
            id="train-string-uppercase",
            family="string_transform",
            split="train",
            input="cat",
            expected="CAT",
            metadata={},
        ),
        Task(
            id="target-string-uppercase",
            family="string_transform",
            split="target_eval",
            input="dog",
            expected="DOG",
            metadata={},
        ),
        Task(
            id="holdout-string-uppercase",
            family="string_transform",
            split="holdout",
            input="owl",
            expected="OWL",
            metadata={},
        ),
        Task(
            id="regression-classification-positive",
            family="classification",
            split="regression",
            input="great work",
            expected="positive",
            metadata={},
        ),
    ]
