from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

from plastic_lab.model_interface import Model
from plastic_lab.tasks import Task
from plastic_lab.update_candidates import CandidateUpdate, make_candidate_update


@dataclass(frozen=True)
class LoRASettings:
    model_name: str
    rank: int
    alpha: int
    dropout: float
    learning_rate: float
    epochs: float
    batch_size: int
    replay_ratio: float
    output_checkpoint_path: Path
    target_modules: list[str] | None
    max_length: int
    max_new_tokens: int
    gradient_accumulation_steps: int
    max_steps: int
    device: str
    torch_dtype: str
    local_files_only: bool
    force_cpu: bool


class PEFTLoRATrainer:
    """Train a causal LM LoRA adapter and save it separately from the base model."""

    def __init__(
        self,
        parent_checkpoint: str,
        candidate_id: str,
        output_dir: str | Path,
    ) -> None:
        self.parent_checkpoint = parent_checkpoint
        self.candidate_id = candidate_id
        self.output_dir = Path(output_dir)

    def train_candidate(
        self,
        base_model: Model,
        adapter_config: dict[str, Any],
        examples: list[Task],
    ) -> CandidateUpdate:
        backend = _load_training_backend()
        settings = _lora_settings(adapter_config, self.output_dir)
        output_dir = settings.output_checkpoint_path
        started_at = time.perf_counter()

        tokenizer = backend.AutoTokenizer.from_pretrained(
            settings.model_name,
            local_files_only=settings.local_files_only,
        )
        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = backend.AutoModelForCausalLM.from_pretrained(
            settings.model_name,
            local_files_only=settings.local_files_only,
        )
        if hasattr(model, "config"):
            model.config.use_cache = False
        _freeze_base_model(model)

        lora_config = backend.LoraConfig(
            task_type=backend.TaskType.CAUSAL_LM,
            r=settings.rank,
            lora_alpha=settings.alpha,
            lora_dropout=settings.dropout,
            target_modules=settings.target_modules,
        )
        adapter_model = backend.get_peft_model(model, lora_config)

        dataset = _CausalLMDataset(
            tokenizer=tokenizer,
            examples=_apply_replay_ratio(examples, settings.replay_ratio),
            prompt_template=str(adapter_config.get("prompt_template", "Input: {input}\nOutput:")),
            response_template=str(adapter_config.get("response_template", " {expected}")),
            max_length=settings.max_length,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        training_args = _training_arguments(backend.TrainingArguments, output_dir, settings, adapter_config)
        trainer = backend.HfTrainer(
            model=adapter_model,
            args=training_args,
            train_dataset=dataset,
            data_collator=backend.DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )
        train_output = trainer.train()
        adapter_model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        training_time_seconds = time.perf_counter() - started_at
        train_metrics = _train_metrics(train_output)

        return make_candidate_update(
            candidate_id=self.candidate_id,
            parent_checkpoint=self.parent_checkpoint,
            update_type="peft_lora_causal_lm",
            adapter_config=dict(adapter_config),
            training_examples=examples,
            metadata={
                "trainer": "PEFTLoRATrainer",
                "adapter_path": str(output_dir),
                "model_name": settings.model_name,
                "rank": settings.rank,
                "alpha": settings.alpha,
                "dropout": settings.dropout,
                "learning_rate": settings.learning_rate,
                "epochs": settings.epochs,
                "batch_size": settings.batch_size,
                "gradient_accumulation_steps": settings.gradient_accumulation_steps,
                "max_steps": settings.max_steps,
                "replay_ratio": settings.replay_ratio,
                "max_new_tokens": settings.max_new_tokens,
                "trainable_parameter_count": _trainable_parameter_count(adapter_model),
                "adapter_size_bytes": _directory_size_bytes(output_dir),
                "training_time_seconds": training_time_seconds,
                "train_runtime": train_metrics.get("train_runtime", training_time_seconds),
                "train_loss": train_metrics.get("train_loss"),
                "optimizer_steps": _optimizer_steps(train_output, train_metrics, settings),
                "eval_time_seconds": 0.0,
                "model_name_or_path": settings.model_name,
                "device": settings.device,
                "torch_dtype": settings.torch_dtype,
                "merged_into_base": False,
                "base_model_frozen": True,
            },
        )


class _CausalLMDataset:
    def __init__(
        self,
        tokenizer: Any,
        examples: list[Task],
        prompt_template: str,
        response_template: str,
        max_length: int,
    ) -> None:
        self.rows = []
        for example in examples:
            text = prompt_template.format(input=example.input, expected=example.expected)
            text += response_template.format(input=example.input, expected=example.expected)
            encoded = tokenizer(
                text,
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_tensors=None,
            )
            encoded["labels"] = list(encoded["input_ids"])
            self.rows.append(encoded)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


@dataclass(frozen=True)
class _TrainingBackend:
    AutoModelForCausalLM: Any
    AutoTokenizer: Any
    DataCollatorForLanguageModeling: Any
    HfTrainer: Any
    TrainingArguments: Any
    LoraConfig: Any
    TaskType: Any
    get_peft_model: Any


def _load_training_backend() -> _TrainingBackend:
    try:
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer as HfTrainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PEFTLoRATrainer requires optional training dependencies. "
            "Install them with: python -m pip install -e \".[train]\""
        ) from exc

    return _TrainingBackend(
        AutoModelForCausalLM=AutoModelForCausalLM,
        AutoTokenizer=AutoTokenizer,
        DataCollatorForLanguageModeling=DataCollatorForLanguageModeling,
        HfTrainer=HfTrainer,
        TrainingArguments=TrainingArguments,
        LoraConfig=LoraConfig,
        TaskType=TaskType,
        get_peft_model=get_peft_model,
    )


def _lora_settings(adapter_config: dict[str, Any], default_output_dir: Path) -> LoRASettings:
    model_name = str(adapter_config.get("model_name", adapter_config.get("model_name_or_path", "")))
    if not model_name:
        raise ValueError("LoRA training requires adapter_config.model_name")
    device = str(adapter_config.get("device", "auto"))
    return LoRASettings(
        model_name=model_name,
        rank=int(adapter_config.get("rank", adapter_config.get("lora_rank", 8))),
        alpha=int(adapter_config.get("alpha", adapter_config.get("lora_alpha", 16))),
        dropout=float(adapter_config.get("dropout", adapter_config.get("lora_dropout", 0.05))),
        learning_rate=float(adapter_config.get("learning_rate", 5e-4)),
        epochs=float(adapter_config.get("epochs", adapter_config.get("num_train_epochs", 1))),
        batch_size=int(adapter_config.get("batch_size", adapter_config.get("per_device_train_batch_size", 1))),
        replay_ratio=float(adapter_config.get("replay_ratio", 0.0)),
        output_checkpoint_path=Path(adapter_config.get("output_checkpoint_path", default_output_dir)),
        target_modules=list(adapter_config.get("target_modules", [])) or None,
        max_length=int(adapter_config.get("max_seq_length", adapter_config.get("max_length", 256))),
        max_new_tokens=int(adapter_config.get("max_new_tokens", 32)),
        gradient_accumulation_steps=int(adapter_config.get("gradient_accumulation", adapter_config.get("gradient_accumulation_steps", 1))),
        max_steps=int(adapter_config.get("max_steps", -1)),
        device=device,
        torch_dtype=str(adapter_config.get("torch_dtype", "auto")),
        local_files_only=bool(adapter_config.get("local_files_only", False)),
        force_cpu=bool(adapter_config.get("force_cpu", False)) or device.lower() == "cpu",
    )


def _freeze_base_model(model: Any) -> None:
    parameters = getattr(model, "parameters", None)
    if parameters is None:
        return
    for parameter in parameters():
        parameter.requires_grad = False


def _apply_replay_ratio(examples: list[Task], replay_ratio: float) -> list[Task]:
    if replay_ratio <= 0 or not examples:
        return examples
    replay_count = max(1, int(len(examples) * replay_ratio))
    return examples + examples[:replay_count]


def _training_arguments(
    training_arguments_cls: Any,
    output_dir: Path,
    settings: LoRASettings,
    adapter_config: dict[str, Any],
) -> Any:
    kwargs = {
        "output_dir": str(output_dir / "trainer_state"),
        "per_device_train_batch_size": settings.batch_size,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "learning_rate": settings.learning_rate,
        "num_train_epochs": settings.epochs,
        "logging_steps": int(adapter_config.get("logging_steps", 1)),
        "save_strategy": "no",
        "report_to": [],
        "remove_unused_columns": False,
        "use_cpu": settings.force_cpu,
    }
    if settings.max_steps > 0:
        kwargs["max_steps"] = settings.max_steps
    try:
        return training_arguments_cls(**kwargs)
    except TypeError:
        kwargs.pop("use_cpu")
        kwargs["no_cuda"] = settings.force_cpu
        return training_arguments_cls(**kwargs)


def _trainable_parameter_count(model: Any) -> int:
    parameters = getattr(model, "parameters", None)
    if parameters is None:
        return 0
    total = 0
    for parameter in parameters():
        if getattr(parameter, "requires_grad", False):
            numel = getattr(parameter, "numel", None)
            total += int(numel() if callable(numel) else 1)
    return total


def _directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _train_metrics(train_output: Any) -> dict[str, Any]:
    metrics = getattr(train_output, "metrics", None)
    return dict(metrics) if isinstance(metrics, dict) else {}


def _optimizer_steps(train_output: Any, metrics: dict[str, Any], settings: LoRASettings) -> int | None:
    global_step = getattr(train_output, "global_step", None)
    if global_step is not None:
        return int(global_step)
    metric_step = metrics.get("global_step")
    if metric_step is not None:
        return int(metric_step)
    if settings.max_steps > 0:
        return settings.max_steps
    return None


PEFTTrainer = PEFTLoRATrainer
PlaceholderPEFTTrainer = PEFTLoRATrainer
