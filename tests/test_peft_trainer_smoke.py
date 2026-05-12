from __future__ import annotations

import json
import uuid
from pathlib import Path

from plastic_lab.tasks import Task
from plastic_lab.update_candidates import make_candidate_update


def test_peft_trainer_path_can_be_smoke_tested_without_downloading_model(monkeypatch) -> None:
    from plastic_lab.experiments import phase1_local_plasticity as experiment

    class MockPEFTTrainer:
        def __init__(self, parent_checkpoint: str, candidate_id: str, output_dir: Path) -> None:
            self.parent_checkpoint = parent_checkpoint
            self.candidate_id = candidate_id
            self.output_dir = Path(output_dir)

        def train_candidate(self, base_model, adapter_config, examples: list[Task]):
            self.output_dir.mkdir(parents=True)
            (self.output_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            return make_candidate_update(
                candidate_id=self.candidate_id,
                parent_checkpoint=self.parent_checkpoint,
                update_type="peft_lora_causal_lm",
                adapter_config={"offset_delta": 1, **adapter_config},
                training_examples=examples,
                metadata={
                    "trainer": "MockPEFTTrainer",
                    "adapter_path": str(self.output_dir),
                    "merged_into_base": False,
                },
            )

    monkeypatch.setattr(experiment, "PEFTLoRATrainer", MockPEFTTrainer)
    config_path = _write_peft_config()

    result = experiment.run_phase1(experiment.load_phase1_config(config_path))

    assert result["decision"] == "accept"
    assert Path(result["candidate_checkpoint_path"]).is_dir()
    assert (Path(result["candidate_checkpoint_path"]) / "adapter_config.json").exists()
    assert result["candidate"]["metadata"]["merged_into_base"] is False


def test_lora_smoke_config_loads_task_file_and_two_generators() -> None:
    from plastic_lab.config import load_phase1_config

    config = load_phase1_config("configs/phase1_lora_smoke.yaml")

    assert config.trainer == "peft"
    assert config.task_data_path == Path("data/lora_smoke/symbolic_transform_tasks.jsonl")
    assert config.candidate_generators == ["naive_lora", "replay_lora"]
    assert str(config.adapter_config["model_name_or_path"]).endswith("SmolLM2-135M-Instruct")
    assert config.adapter_config["local_files_only"] is True
    assert config.adapter_config["gradient_accumulation"] == 4
    assert config.adapter_config["max_seq_length"] == 256


def test_lora_replay_fast_demo_config_is_cpu_bounded() -> None:
    from plastic_lab.config import load_phase1_config

    config = load_phase1_config("configs/phase1_lora_replay_fast_demo.yaml")

    assert config.trainer == "peft"
    assert config.candidate_generators == ["naive_lora", "replay_lora"]
    assert config.adapter_config["model_name_or_path"] == "models/SmolLM2-135M-Instruct"
    assert config.adapter_config["local_files_only"] is True
    assert config.adapter_config["device"] == "cpu"
    assert config.adapter_config["rank"] == 2
    assert config.adapter_config["alpha"] == 4
    assert config.adapter_config["dropout"] == 0.0
    assert config.adapter_config["epochs"] == 1
    assert config.adapter_config["batch_size"] == 1
    assert config.adapter_config["gradient_accumulation"] == 1
    assert config.adapter_config["max_seq_length"] == 128
    assert config.adapter_config["max_new_tokens"] == 32
    assert config.adapter_config["max_train_examples"] == 4
    assert config.adapter_config["max_target_examples"] == 4
    assert config.adapter_config["max_replay_examples"] == 4
    assert config.adapter_config["max_steps"] == 2
    assert config.adapter_config["max_eval_examples_per_split"] == 4
    assert config.adapter_config["max_eval_per_split"] == 4
    assert config.adapter_config["time_limit_seconds"] == 600


def test_lora_smoke_experiment_uses_mocked_naive_and_replay_candidates(monkeypatch) -> None:
    from plastic_lab.experiments import phase1_local_plasticity as experiment

    trained: list[tuple[str, float, int]] = []

    class MockPEFTTrainer:
        def __init__(self, parent_checkpoint: str, candidate_id: str, output_dir: Path) -> None:
            self.parent_checkpoint = parent_checkpoint
            self.candidate_id = candidate_id
            self.output_dir = Path(output_dir)

        def train_candidate(self, base_model, adapter_config, examples: list[Task]):
            adapter_path = Path(adapter_config["output_checkpoint_path"])
            adapter_path.mkdir(parents=True, exist_ok=True)
            (adapter_path / "adapter_config.json").write_text("{}", encoding="utf-8")
            trained.append((self.candidate_id, float(adapter_config.get("replay_ratio", 0.0)), len(examples)))
            return make_candidate_update(
                candidate_id=self.candidate_id,
                parent_checkpoint=self.parent_checkpoint,
                update_type="peft_lora_causal_lm",
                adapter_config=dict(adapter_config),
                training_examples=examples,
                metadata={
                    "trainer": "MockPEFTTrainer",
                    "adapter_path": str(adapter_path),
                    "merged_into_base": False,
                    "base_model_frozen": True,
                    "trainable_parameter_count": 12,
                    "adapter_size_bytes": 2,
                    "training_time_seconds": 0.01,
                    "model_name_or_path": adapter_config["model_name_or_path"],
                    "device": adapter_config["device"],
                    "torch_dtype": adapter_config["torch_dtype"],
                },
            )

    monkeypatch.setattr(experiment, "PEFTLoRATrainer", MockPEFTTrainer)
    config_path = _write_lora_smoke_config()

    result = experiment.run_phase1(experiment.load_phase1_config(config_path))

    assert [item[0] for item in trained] == ["lora-smoke-naive_lora", "lora-smoke-replay_lora"]
    assert trained[0][1] == 0.0
    assert trained[1][1] == 0.5
    assert trained[1][2] > trained[0][2]
    assert result["decision"] == "accept"
    assert result["selected_candidate_id"] == "lora-smoke-replay_lora"
    assert result["trainable_parameter_count"] == 12
    assert result["adapter_size_bytes"] == 2
    assert result["training_time_seconds"] == 0.01
    assert result["eval_time_seconds"] is not None
    assert result["model_name_or_path"] == "mock-local-model"
    assert result["device"] == "auto"
    assert result["torch_dtype"] == "auto"
    assert len(result["candidate_evaluations"]) == 2
    assert Path(result["candidate_checkpoint_path"]).is_dir()
    assert result["candidate"]["metadata"]["merged_into_base"] is False


def test_lora_candidate_training_examples_are_capped_for_cpu_demo(monkeypatch) -> None:
    from plastic_lab.experiments import phase1_local_plasticity as experiment

    trained: list[tuple[str, list[str]]] = []

    class MockPEFTTrainer:
        def __init__(self, parent_checkpoint: str, candidate_id: str, output_dir: Path) -> None:
            self.parent_checkpoint = parent_checkpoint
            self.candidate_id = candidate_id
            self.output_dir = Path(output_dir)

        def train_candidate(self, base_model, adapter_config, examples: list[Task]):
            adapter_path = Path(adapter_config["output_checkpoint_path"])
            adapter_path.mkdir(parents=True, exist_ok=True)
            (adapter_path / "adapter_config.json").write_text("{}", encoding="utf-8")
            trained.append((self.candidate_id, [task.id for task in examples]))
            return make_candidate_update(
                candidate_id=self.candidate_id,
                parent_checkpoint=self.parent_checkpoint,
                update_type="peft_lora_causal_lm",
                adapter_config=dict(adapter_config),
                training_examples=examples,
                metadata={
                    "trainer": "MockPEFTTrainer",
                    "adapter_path": str(adapter_path),
                    "merged_into_base": False,
                    "base_model_frozen": True,
                },
            )

    monkeypatch.setattr(experiment, "PEFTLoRATrainer", MockPEFTTrainer)
    config_path = _write_lora_limited_config()

    experiment.run_phase1(experiment.load_phase1_config(config_path))

    assert trained[0][0] == "lora-limited-naive_lora"
    assert trained[0][1] == ["train-0", "train-1", "train-2", "train-3"]
    assert trained[1][0] == "lora-limited-replay_lora"
    assert trained[1][1] == [
        "train-0",
        "train-1",
        "train-2",
        "train-3",
        "regression-0",
        "regression-1",
        "regression-2",
        "regression-3",
    ]


def test_lora_timeout_rejects_candidate_and_continues_with_next(monkeypatch, capsys) -> None:
    from plastic_lab.experiments import phase1_local_plasticity as experiment

    trained: list[str] = []

    class MockPEFTTrainer:
        def __init__(self, parent_checkpoint: str, candidate_id: str, output_dir: Path) -> None:
            self.parent_checkpoint = parent_checkpoint
            self.candidate_id = candidate_id
            self.output_dir = Path(output_dir)

        def train_candidate(self, base_model, adapter_config, examples: list[Task]):
            adapter_path = Path(adapter_config["output_checkpoint_path"])
            adapter_path.mkdir(parents=True, exist_ok=True)
            (adapter_path / "adapter_config.json").write_text("{}", encoding="utf-8")
            trained.append(self.candidate_id)
            return make_candidate_update(
                candidate_id=self.candidate_id,
                parent_checkpoint=self.parent_checkpoint,
                update_type="peft_lora_causal_lm",
                adapter_config=dict(adapter_config),
                training_examples=examples,
                metadata={
                    "trainer": "MockPEFTTrainer",
                    "adapter_path": str(adapter_path),
                    "merged_into_base": False,
                    "base_model_frozen": True,
                    "optimizer_steps": 1,
                    "train_runtime": 0.01,
                    "train_loss": 0.2,
                    "trainable_parameter_count": 12,
                    "adapter_size_bytes": 2,
                },
            )

    monkeypatch.setattr(experiment, "PEFTLoRATrainer", MockPEFTTrainer)
    config_path = _write_lora_timeout_config()

    result = experiment.run_phase1(experiment.load_phase1_config(config_path))

    assert trained == ["lora-timeout-naive_lora", "lora-timeout-replay_lora"]
    assert "CPU PEFT run with multiple candidates can be slow" in capsys.readouterr().out
    assert result["decision"] == "reject"
    assert result["active_checkpoint_id"] == "base"
    assert all(item["candidate_result"]["timed_out"] for item in result["candidate_evaluations"])
    assert all("timed_out" in item["candidate_result"]["reject_reason"] for item in result["candidate_evaluations"])
    assert result["candidate_summaries"][0]["optimizer_steps"] == 1
    assert result["candidate_summaries"][0]["train_runtime"] == 0.01
    assert result["candidate_summaries"][0]["train_loss"] == 0.2
    assert result["candidate_summaries"][0]["trainable_params"] == 12
    assert result["candidate_summaries"][0]["adapter_size"] == 2
    assert result["candidate_summaries"][0]["active_checkpoint_after_decision"] == "base"


def _write_peft_config() -> Path:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    config_path = root / "phase1_peft_smoke.yaml"
    payload = {
        "run_id": "peft-smoke",
        "seed": 7,
        "task_data_path": "data/toy_tasks.yaml",
        "results_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "initial_checkpoint_id": "base",
        "trainer": "peft",
        "adapter_config": {
            "model_name": "mock-local-model",
            "rank": 4,
            "alpha": 8,
            "dropout": 0.0,
            "learning_rate": 0.001,
            "epochs": 1,
            "batch_size": 1,
            "replay_ratio": 0.5,
            "offset_delta": 1,
        },
        "min_target_delta": 0.2,
        "min_holdout_delta": 0.0,
        "max_regression_drop": 1.0,
    }
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_path


def _write_lora_timeout_config() -> Path:
    config_path = _write_lora_smoke_config()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["run"]["run_id"] = "lora-timeout"
    payload["device"] = "cpu"
    payload["time_limit_seconds"] = 0
    payload["max_steps"] = 1
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_path


def _write_lora_limited_config() -> Path:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    task_path = root / "tasks.jsonl"
    rows = []
    for index in range(6):
        rows.append(
            {
                "id": f"train-{index}",
                "family": "arithmetic",
                "split": "train",
                "input": f"add({index},1)",
                "expected": index + 1,
                "metadata": {},
            }
        )
    rows.extend(
        [
            {
                "id": "target-0",
                "family": "arithmetic",
                "split": "target_eval",
                "input": "add(10,1)",
                "expected": 11,
                "metadata": {},
            },
            {
                "id": "holdout-0",
                "family": "arithmetic",
                "split": "holdout",
                "input": "add(11,1)",
                "expected": 12,
                "metadata": {},
            },
        ]
    )
    for index in range(6):
        rows.append(
            {
                "id": f"regression-{index}",
                "family": "classification",
                "split": "regression",
                "input": f"label({index})",
                "expected": "stable",
                "metadata": {},
            }
        )
    task_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    config_path = root / "phase1_lora_limited.yaml"
    payload = {
        "run": {"run_id": "lora-limited", "seed": 7, "reset_run": True},
        "checkpoint": {"active_policy": "fresh_base"},
        "trainer": "peft",
        "task_file": str(task_path),
        "results_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "initial_checkpoint_id": "base",
        "candidate_generators": ["naive_lora", "replay_lora"],
        "model_name_or_path": "mock-local-model",
        "local_files_only": True,
        "device": "cpu",
        "torch_dtype": "auto",
        "target_family": "arithmetic",
        "rank": 2,
        "alpha": 4,
        "dropout": 0.0,
        "learning_rate": 0.001,
        "epochs": 1,
        "batch_size": 1,
        "gradient_accumulation": 1,
        "replay_ratio": 0.5,
        "output_checkpoint_path": str(root / "adapter_outputs"),
        "max_target_examples": 4,
        "max_replay_examples": 4,
        "max_eval_per_split": 4,
        "max_new_tokens": 32,
        "max_seq_length": 128,
        "min_target_delta": 0.2,
        "min_holdout_score": 1.0,
        "max_regression_drop": 0.0,
    }
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_path


def _write_lora_smoke_config() -> Path:
    root = Path("test_runs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    config_path = root / "phase1_lora_smoke.yaml"
    payload = {
        "run": {"run_id": "lora-smoke", "seed": 7, "reset_run": True},
        "checkpoint": {"active_policy": "fresh_base"},
        "trainer": "peft",
        "task_file": "data/toy_tasks.yaml",
        "results_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "initial_checkpoint_id": "base",
        "candidate_generators": ["naive_lora", "replay_lora"],
        "model_name_or_path": "mock-local-model",
        "local_files_only": True,
        "device": "auto",
        "torch_dtype": "auto",
        "target_family": "arithmetic",
        "rank": 4,
        "alpha": 8,
        "dropout": 0.0,
        "learning_rate": 0.001,
        "epochs": 1,
        "batch_size": 1,
        "gradient_accumulation": 4,
        "replay_ratio": 0.5,
        "output_checkpoint_path": str(root / "adapter_outputs"),
        "max_new_tokens": 8,
        "max_seq_length": 256,
        "min_target_delta": 0.2,
        "min_holdout_score": 1.0,
        "max_regression_drop": 0.0,
    }
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_path


def test_peft_lora_trainer_uses_mocks_and_saves_separate_adapter(monkeypatch) -> None:
    from plastic_lab.training import peft_trainer
    from plastic_lab.training.peft_trainer import PEFTLoRATrainer

    freeze_observed = {"all_frozen": False}

    class FakeParameter:
        def __init__(self) -> None:
            self.requires_grad = True

    class FakeHFModel:
        def __init__(self) -> None:
            self.config = type("Config", (), {"use_cache": True})()
            self.params = [FakeParameter(), FakeParameter()]

        def parameters(self):
            return iter(self.params)

        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapter_model.safetensors").write_text("mock", encoding="utf-8")

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_name, local_files_only=False):
            assert model_name == "mock-model"
            assert local_files_only is True
            return FakeHFModel()

    class FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"

        def __call__(self, text, max_length, truncation, padding, return_tensors):
            return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}

        def save_pretrained(self, path):
            (Path(path) / "tokenizer.json").write_text("{}", encoding="utf-8")

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_name, local_files_only=False):
            return FakeTokenizer()

    class FakeLoraConfig:
        def __init__(self, **kwargs):
            assert kwargs["r"] == 4
            assert kwargs["lora_alpha"] == 8
            assert kwargs["lora_dropout"] == 0.1

    class FakeTaskType:
        CAUSAL_LM = "CAUSAL_LM"

    def fake_get_peft_model(model, config):
        freeze_observed["all_frozen"] = all(not param.requires_grad for param in model.parameters())
        return model

    class FakeTrainingArguments:
        def __init__(self, **kwargs):
            assert kwargs["learning_rate"] == 0.001
            assert kwargs["num_train_epochs"] == 2
            assert kwargs["per_device_train_batch_size"] == 1
            assert kwargs["gradient_accumulation_steps"] == 4
            assert kwargs["max_steps"] == 3
            assert kwargs["use_cpu"] is False

    class FakeDataCollator:
        def __init__(self, tokenizer, mlm):
            assert mlm is False

    class FakeHfTrainer:
        def __init__(self, model, args, train_dataset, data_collator):
            assert len(train_dataset) == 2

        def train(self):
            return None

    monkeypatch.setattr(
        peft_trainer,
        "_load_training_backend",
        lambda: peft_trainer._TrainingBackend(
            AutoModelForCausalLM=FakeAutoModel,
            AutoTokenizer=FakeAutoTokenizer,
            DataCollatorForLanguageModeling=FakeDataCollator,
            HfTrainer=FakeHfTrainer,
            TrainingArguments=FakeTrainingArguments,
            LoraConfig=FakeLoraConfig,
            TaskType=FakeTaskType,
            get_peft_model=fake_get_peft_model,
        ),
    )
    output_dir = Path("test_runs") / uuid.uuid4().hex / "adapter"
    trainer = PEFTLoRATrainer(parent_checkpoint="base", candidate_id="candidate", output_dir=output_dir)

    candidate = trainer.train_candidate(
        base_model=object(),
        adapter_config={
            "model_name": "mock-model",
            "rank": 4,
            "alpha": 8,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "epochs": 2,
            "batch_size": 1,
            "gradient_accumulation": 4,
            "max_steps": 3,
            "replay_ratio": 1.0,
            "local_files_only": True,
            "output_checkpoint_path": str(output_dir),
        },
        examples=[Task(id="t1", split="train", input=1, expected=2, metadata={})],
    )

    assert freeze_observed["all_frozen"] is True
    assert candidate.metadata["trainer"] == "PEFTLoRATrainer"
    assert candidate.metadata["merged_into_base"] is False
    assert candidate.metadata["base_model_frozen"] is True
    assert (output_dir / "adapter_model.safetensors").exists()
    assert (output_dir / "tokenizer.json").exists()
