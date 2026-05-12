from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class Phase1Config:
    run_id: str
    seed: int
    fast_dev_run: bool
    task_data_path: Path
    results_dir: Path
    checkpoint_dir: Path
    initial_checkpoint_id: str
    reset_run: bool
    active_policy: str
    trainer: str
    adapter_config: dict[str, Any]
    candidate_generators: list[str]
    min_target_delta: float
    min_holdout_delta: float
    min_holdout_score: float
    max_regression_drop: float
    target_weight: float
    holdout_weight: float
    regression_weight: float
    phase2_advisor: dict[str, Any]

    @property
    def run_checkpoint_dir(self) -> Path:
        if self.checkpoint_dir.name == self.run_id:
            return self.checkpoint_dir
        return self.checkpoint_dir / self.run_id


def load_phase1_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Phase1Config:
    raw = load_mapping(path)
    if overrides:
        raw = apply_overrides(raw, overrides)
    run = dict(raw.get("run", {}))
    checkpoint = dict(raw.get("checkpoint", {}))
    run_id = run.get("run_id", raw.get("run_id"))
    seed = run.get("seed", raw.get("seed"))
    fast_dev_run = bool(run.get("fast_dev_run", raw.get("fast_dev_run", False)))
    reset_run = bool(run.get("reset_run", raw.get("reset_run", False)))
    active_policy = str(checkpoint.get("active_policy", raw.get("active_policy", "latest_accepted")))
    required = {
        "results_dir",
        "checkpoint_dir",
        "initial_checkpoint_id",
        "trainer",
        "max_regression_drop",
    }
    missing = required.difference(raw)
    task_path = raw.get("task_data_path", raw.get("task_file"))
    if task_path is None:
        missing.add("task_data_path")
    if run_id is None:
        missing.add("run.run_id")
    if seed is None:
        missing.add("run.seed")
    if missing:
        raise ValueError(f"Missing config keys: {sorted(missing)}")
    if active_policy not in {"fresh_base", "latest_accepted"}:
        raise ValueError(f"Unsupported checkpoint.active_policy: {active_policy}")

    return Phase1Config(
        run_id=str(run_id),
        seed=int(seed),
        fast_dev_run=fast_dev_run,
        task_data_path=Path(str(task_path)),
        results_dir=Path(str(raw["results_dir"])),
        checkpoint_dir=Path(str(raw["checkpoint_dir"])),
        initial_checkpoint_id=str(raw["initial_checkpoint_id"]),
        reset_run=reset_run,
        active_policy=active_policy,
        trainer=str(raw["trainer"]),
        adapter_config=_adapter_config(raw),
        candidate_generators=list(
            raw.get("candidate_generators", ["naive_lora"] if str(raw["trainer"]) == "peft" else ["target_only"])
        ),
        min_target_delta=float(raw["min_target_delta"]),
        min_holdout_delta=float(raw.get("min_holdout_delta", 0.0)),
        min_holdout_score=float(raw.get("min_holdout_score", raw.get("min_holdout_delta", 0.0))),
        max_regression_drop=float(raw["max_regression_drop"]),
        target_weight=float(raw.get("target_weight", 1.0)),
        holdout_weight=float(raw.get("holdout_weight", 1.0)),
        regression_weight=float(raw.get("regression_weight", 1.0)),
        phase2_advisor=dict(raw.get("phase2_advisor", {})) if isinstance(raw.get("phase2_advisor", {}), dict) else {},
    )


def _adapter_config(raw: dict[str, Any]) -> dict[str, Any]:
    keys = _adapter_config_keys()
    if "adapter_config" in raw:
        config = dict(raw["adapter_config"])
    else:
        config = {key: raw[key] for key in keys if key in raw}
    config.update(_training_config(raw))
    config.update(_evaluation_config(raw))
    return config


def _adapter_config_keys() -> set[str]:
    return {
        "model_name",
        "model_name_or_path",
        "local_files_only",
        "rank",
        "alpha",
        "lora_alpha",
        "dropout",
        "learning_rate",
        "epochs",
        "batch_size",
        "replay_ratio",
        "output_checkpoint_path",
        "max_new_tokens",
        "max_seq_length",
        "max_length",
        "gradient_accumulation",
        "gradient_accumulation_steps",
        "device",
        "torch_dtype",
        "target_modules",
        "target_family",
        "target_families",
        "evaluator",
        "prompt_template",
        "response_template",
        "force_cpu",
        "max_target_examples",
        "max_train_examples",
        "max_replay_examples",
        "max_steps",
        "max_eval_per_split",
        "max_eval_examples_per_split",
        "max_target_eval_examples",
        "max_holdout_examples",
        "max_regression_examples",
        "max_general_examples",
        "time_limit_seconds",
        "candidate_overrides",
        "dry_run_pruning",
        "phase3a_candidate_expansion",
        "phase3b_harder_ranking",
        "synthetic_replay_enabled",
    }


def _training_config(raw: dict[str, Any]) -> dict[str, Any]:
    section = raw.get("training", {})
    if not isinstance(section, dict):
        return {}
    keys = _adapter_config_keys()
    aliases = {
        "max_examples": "max_train_examples",
        "max_target_examples": "max_train_examples",
    }
    return _mapped_section(section, keys, aliases)


def _evaluation_config(raw: dict[str, Any]) -> dict[str, Any]:
    section = raw.get("evaluation", {})
    if not isinstance(section, dict):
        return {}
    keys = _adapter_config_keys()
    aliases = {
        "max_examples_per_split": "max_eval_examples_per_split",
    }
    return _mapped_section(section, keys, aliases)


def _mapped_section(
    section: dict[str, Any],
    allowed_keys: set[str],
    aliases: dict[str, str],
) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for key, value in section.items():
        target_key = aliases.get(str(key), str(key))
        if target_key in allowed_keys:
            mapped[target_key] = value
    return mapped


def load_mapping(path: str | Path) -> dict[str, Any]:
    """Load JSON-compatible YAML without adding a parser dependency."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in {path}")
    return payload


def parse_cli_overrides(args: Sequence[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    index = 0
    while index < len(args):
        key = args[index]
        if not key.startswith("--") or key == "--":
            raise ValueError(f"Expected override key like --run.seed, got {key!r}")
        if index + 1 >= len(args):
            raise ValueError(f"Missing value for override {key}")
        dotted_key = key[2:]
        if not dotted_key or "." not in dotted_key:
            raise ValueError(f"Override key must be dotted, got {key!r}")
        _set_dotted(overrides, dotted_key, _parse_scalar(args[index + 1]))
        index += 2
    return overrides


def apply_overrides(raw: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    patched = deepcopy(raw)
    _deep_update(patched, overrides)
    return patched


def _deep_update(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)


def _set_dotted(target: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    current = target
    for part in parts[:-1]:
        if not part:
            raise ValueError(f"Invalid dotted override key: {dotted_key!r}")
        child = current.setdefault(part, {})
        if not isinstance(child, dict):
            raise ValueError(f"Override path conflicts with scalar value: {dotted_key!r}")
        current = child
    leaf = parts[-1]
    if not leaf:
        raise ValueError(f"Invalid dotted override key: {dotted_key!r}")
    current[leaf] = value


def _parse_scalar(value: str) -> int | float | bool | str:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value
