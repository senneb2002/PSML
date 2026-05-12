# Plastic Small Model Lab

Phase 1 is a deterministic local-plasticity harness. It keeps the base model frozen and tests whether an adapter candidate should become the active local checkpoint.

The default tests and toy experiment download no real model. Optional PEFT/LoRA training is available behind the `train` extra.

## Run

Install locally with test tools:

```bash
python -m pip install -e ".[dev]"
```

Run tests:

```bash
python -m pytest -q
```

Run the Phase 1 toy experiment:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity --config configs/phase1_toy.yaml
```

Generate a Markdown report from the latest Phase 1 result:

```bash
python -m plastic_lab.reports.phase1_summary \
  --results-glob "results/phase1/*.json" \
  --out reports/phase1_latest.md
```

Generate a run history report:

```bash
python -m plastic_lab.reports.phase1_history \
  --results-glob "results/phase1/*.json" \
  --out reports/phase1_history.md
```

Generate an aggregate candidate comparison report:

```bash
python -m plastic_lab.reports.phase1_compare \
  --results-glob "results/phase1/*.json" \
  --out reports/phase1_compare.md
```

The toy config writes:

- result JSON: `results/phase1/phase1_toy.json`
- experience/outcome JSONL: `results/phase1_experience/phase1_toy.jsonl`
- Markdown report: `reports/phase1_latest.md`
- History report: `reports/phase1_history.md`
- Comparison report: `reports/phase1_compare.md`
- checkpoint ledger: `checkpoints/phase1_toy/ledger.json`
- active pointer: `checkpoints/phase1_toy/ACTIVE.json`
- candidate directories: `checkpoints/phase1_toy/<candidate_id>/`

## Phase 1 Flow

1. Load config.
2. Load tasks from `data/toy_tasks.yaml`.
3. Generate one or more candidate adapter updates.
4. Evaluate each candidate old-vs-new against the current accepted checkpoint.
5. Aggregate target, holdout, regression, and general split scores for every candidate.
6. Accept only candidates that improve target, meet holdout minimums, and keep regression drop within budget.
7. Select the acceptable candidate with the highest weighted score.
8. Commit the selected candidate to the checkpoint ledger, or mark candidates rejected and rollback the active pointer.
9. Write machine-readable JSON under `results/phase1/`.
10. Write per-candidate and per-task experience/outcome JSONL under `results/phase1_experience/`.
11. Print a concise CLI summary.

Weighted score:

```text
target_delta * target_weight
+ holdout_delta * holdout_weight
+ regression_delta * regression_weight
```

## Fake Candidate Generators

The fake harness supports configurable candidate generators:

- `target_only`: improves target and holdout tasks, but damages regression tasks.
- `target_with_replay`: improves target and holdout tasks while preserving regression tasks with replay overrides.

Fake adapters support several inspectable rule types:

- `exact_override`: memorizes specific input-output pairs.
- `pattern_rule`: generalizes within a task family.
- `noisy_pattern_rule`: improves target tasks but can fail holdout tasks.
- `interfering_rule`: improves one family while damaging another.
- `replay_protected_rule`: preserves examples included in the replay set.
- `capacity_limited_rule`: stores only up to a configured number of rules/examples.

The toy suite includes multiple task families:

- `arithmetic`
- `string_transform`
- `key_value_recall`
- `classification`
- `simple_code_edit`

Each task records `id`, `family`, `split`, `input`, `expected`, and `metadata`. Reports group per-task diagnostics by family so cross-family regressions are visible.

Configure them in `configs/phase1_toy.yaml`:

```json
{
  "run": {
    "run_id": "phase1_toy",
    "seed": 7,
    "reset_run": true
  },
  "checkpoint": {
    "active_policy": "fresh_base"
  },
  "candidate_generators": ["target_only", "target_with_replay"],
  "min_target_delta": 0.2,
  "min_holdout_score": 1.0,
  "max_regression_drop": 0.0,
  "target_weight": 1.0,
  "holdout_weight": 0.5,
  "regression_weight": 1.0
}
```

The Markdown report includes the full candidate search, not only the selected winner.

## Fresh vs Continual Runs

Phase 1 can either start from the base checkpoint or continue from the latest accepted checkpoint.

Fresh run:

```json
{
  "run": {
    "reset_run": true,
    "seed": 7,
    "run_id": "phase1_toy"
  },
  "checkpoint": {
    "active_policy": "fresh_base"
  }
}
```

Continual run:

```json
{
  "run": {
    "reset_run": false,
    "seed": 7,
    "run_id": "phase1_toy"
  },
  "checkpoint": {
    "active_policy": "latest_accepted"
  }
}
```

Every result JSON records:

- `run_mode`: `fresh` or `continual`
- `starting_checkpoint_id`
- `starting_checkpoint_path`
- `active_policy`
- `reset_run`

## Running a real local LoRA Phase 1 experiment

`src/plastic_lab/training/peft_trainer.py` contains `PEFTLoRATrainer`, an optional Hugging Face PEFT/LoRA trainer for causal language models.

Install optional training dependencies:

```bash
python -m pip install -e ".[train]"
```

For development plus real LoRA support:

```bash
pip install -e ".[dev,train]"
```

Run the sample LoRA config:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity --config configs/phase1_lora_local.yaml
```

Run the local LoRA smoke config with naive and replay LoRA candidates:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_smoke.yaml
```

Recommended CPU demo:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_replay_fast_demo.yaml
```

This uses the local SmolLM2 path `models/SmolLM2-135M-Instruct`, `local_files_only: true`, CPU mode, LoRA rank `2`, one epoch, gradient accumulation `1`, and capped training sets:

- `naive_lora`: up to 4 target training examples
- `replay_lora`: up to 4 target training examples plus up to 4 regression replay examples
- `max_steps: 2`
- `time_limit_seconds: 600`
- `max_eval_examples_per_split: 4`

It is the quickest real-LoRA way to exercise both candidate paths on CPU while still using the same old-vs-new evaluation, candidate selection, checkpoint ledger, rollback, and report system.

Small multi-family benchmark:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_symbolic_small.yaml
```

This config uses `data/benchmarks/symbolic_small/`, a split JSONL benchmark with 30 train, 20 target eval, 20 holdout, and 50 regression tasks across:

- `string_transform`
- `classification_label`
- `simple_code_edit`

The benchmark keeps the same local SmolLM2 CPU LoRA setup and supports CLI overrides for budget controls, for example:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_symbolic_small.yaml \
  --run.seed 3 \
  --run.run_id symbolic_seed_3 \
  --training.max_train_examples 8 \
  --training.max_replay_examples 8 \
  --evaluation.max_examples_per_split 8
```

Phase 1 reports include both family-level and family/split-level metric tables for this benchmark.

Regression-stress benchmark config:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_symbolic_regression_stress.yaml
```

This uses the same `symbolic_small` benchmark and SmolLM2 CPU LoRA settings, but gives candidates different budgets:

- `naive_lora`: target-only training, learning rate `5e-4`, 12 train examples, 0 replay examples.
- `replay_lora`: target plus replay training, learning rate `2e-4`, 12 train examples, 12 replay examples.

The regression split includes close cases that should resist careless fine-tuning, including snake_case outputs that must stay snake_case, labels that must not be normalized, and code snippets that must be returned unchanged. Acceptance allows only `max_regression_drop: 0.05`.

Contrastive symbolic benchmark:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_symbolic_contrastive.yaml
```

This benchmark is built around near-conflicting symbolic operations. Target families train `uppercase`, `reverse`, and `prefix_x`, while regression families include `do_not_uppercase`, `literal_uppercase`, `do_not_reverse`, `literal_reverse`, `do_not_prefix`, and `remove_prefix_x`. The goal is to make target-only updates more likely to over-apply transformations, while replay updates have protected examples for preserving regression behavior.

Coding contrastive mini-benchmark:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_coding_contrastive.yaml
```

This benchmark uses short Python function-edit tasks. Inputs include an instruction plus a function, and expected outputs are only the corrected function. Target families cover string normalization, invoice/VAT-like validation, and small math utility fixes. Regression families include similar functions that should stay unchanged, functions needing a different transformation, and literal/code-format preservation cases.

Evaluator options:

```json
{
  "evaluation": {
    "evaluator": "normalized_exact"
  }
}
```

Use `"pytest"` to run task metadata `test_code` against the generated function in a temporary subprocess with a timeout. The coding benchmark includes `function_name`, `test_code`, and `timeout_seconds` metadata on target, holdout, and regression examples.

Tiny real-repo coding benchmark:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_tiny_repo_pytest.yaml
```

This benchmark pairs a miniature Python package under `benchmarks/tiny_repo/` with function-level Phase 1 tasks in `data/benchmarks/tiny_repo_coding/`. Tasks include the instruction, relevant function source, expected corrected function, and pytest `test_code`. The evaluator is `pytest`, so candidate outputs are checked behaviorally in subprocesses with per-task timeouts.

Each Phase 1 run also writes an annotation-friendly JSONL file under `results/phase1_experience/<run_id>.jsonl`. It contains one `candidate_outcome` row per candidate and one `task_outcome` row per evaluated task, including the prompt/input, expected output, old/new outputs, scores, candidate eligibility, selected status, reject reason, and checkpoint context. This is intentionally separate from the main result JSON so future Phase 2 annotation work can consume a simple appendable stream without changing the rollback protocol.

Fast Phase 2B non-toy diversity collection:

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_symbolic_contrastive_diverse_fast.yaml
```

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_coding_contrastive_pytest_diverse_fast.yaml
```

```bash
python -m plastic_lab.experiments.phase1_local_plasticity \
  --config configs/phase1_lora_tiny_repo_pytest_diverse_fast.yaml
```

These configs use four recipes per run: `naive_lora_high_lr`, `naive_lora_low_lr`, `replay_lora_low_replay`, and `replay_lora_high_lr`. They keep CPU budgets small with `max_steps: 4`, four train examples, four replay examples, and four eval examples per split. Every candidate appends a row to `data/outcomes/phase1_candidate_outcomes.jsonl`, which can be summarized with:

```bash
python -m plastic_lab.phase2.report \
  --outcomes data/outcomes/phase1_candidate_outcomes.jsonl \
  --out reports/phase2_outcome_analysis.md
```

Phase 1 budget controls:

- `max_train_examples`: cap target training examples.
- `max_replay_examples`: cap replay/regression examples.
- `max_steps`: cap optimizer steps in Hugging Face Trainer.
- `max_eval_examples_per_split`: cap evaluation examples per split.
- `time_limit_seconds`: mark an over-budget candidate as timed out and reject it safely after training returns.

If `device: cpu` and more than one PEFT candidate is configured, the CLI prints a slowness warning before training starts.

Expected CLI shape:

```text
phase1 run_id=phase1_lora_local decision=<accept|reject> target_delta=<n> holdout_delta=<n> regression_delta=<n> active=<checkpoint>
```

Expected files:

- result JSON: `results/phase1/phase1_lora_local.json`
- experience/outcome JSONL: `results/phase1_experience/phase1_lora_local.jsonl`
- checkpoint ledger: `checkpoints/phase1_lora_local/ledger.json`
- active pointer: `checkpoints/phase1_lora_local/ACTIVE.json`
- LoRA adapter artifacts: `checkpoints/phase1_lora_local/<candidate_id>/`

The smoke config supports:

- `model_name_or_path`
- `local_files_only`
- `task_file`
- `candidate_generators`: `naive_lora`, `replay_lora`
- LoRA `rank`, `alpha`, `dropout`
- `learning_rate`, `epochs`, `batch_size`
- `max_new_tokens`
- `seed`

The current smoke config uses:

```text
HuggingFaceTB/SmolLM2-135M-Instruct
```

It is configured conservatively:

- LoRA rank `4`
- alpha `8`
- dropout `0.05`
- batch size `1`
- gradient accumulation `4`
- epochs `2`
- max sequence length `256`
- `local_files_only: true`

The full smoke config is more thorough than the CPU demo and can be slow on CPU. Use `configs/phase1_lora_replay_fast_demo.yaml` first when validating a local machine setup.

Real-training result JSON includes:

- `trainable_parameter_count`
- `adapter_size_bytes`
- `training_time_seconds`
- `eval_time_seconds`
- `model_name_or_path`
- `device`
- `torch_dtype`

The sample config uses `sshleifer/tiny-gpt2` and tiny training settings. For a fully local run, download or place a causal LM on disk and set:

```json
{
  "model_name": "path/to/local/model",
  "local_files_only": true,
  "rank": 8,
  "alpha": 16,
  "dropout": 0.05,
  "learning_rate": 0.0005,
  "epochs": 1,
  "batch_size": 1,
  "replay_ratio": 0.25,
  "output_checkpoint_path": "checkpoints/phase1_lora_local/my_candidate"
}
```

The PEFT trainer:

- keeps the base model frozen
- trains LoRA adapter weights only
- saves adapter artifacts under `checkpoints/<run_id>/<candidate_id>/`
- does not merge the adapter into the base model
- returns a `CandidateUpdate` with adapter metadata

Hardware caveats:

- GPU is not required by the harness, but real LoRA training is much faster with one.
- CPU runs should use a very small model, small batch size, and low epoch count.
- The first run may download model files unless `local_files_only` is true and the model already exists locally.
- Tests still use the fake path and mocks; they do not download a model or require a GPU.

### Troubleshooting Real LoRA Runs

CUDA out of memory:

- Lower `max_seq_length`.
- Keep `batch_size` at `1`.
- Increase `gradient_accumulation` instead of batch size.
- Use a smaller model or CPU-only mode for smoke checks.

Model not found:

- Confirm the model name or local path in `model_name_or_path`.
- If using a local path, make sure it contains model and tokenizer files.

`local_files_only` failure:

- The model is not present in the local Hugging Face cache or path.
- Set `local_files_only: false` for a one-time download, or download the model manually first.

Slow CPU training:

- Prefer `configs/phase1_lora_replay_fast_demo.yaml` for the first local check.
- Use the smoke dataset only.
- Keep epochs low.
- Keep sequence length low.
- Expect CPU LoRA runs to be slow even with a small model.

Exact-match scores all zero:

- Inspect generated outputs in the per-task diagnostics.
- Exact-match evaluation is intentionally strict.
- Check prompt/response templates for extra whitespace or formatting drift.
- Start with tiny symbolic tasks whose expected outputs are short and unambiguous.
