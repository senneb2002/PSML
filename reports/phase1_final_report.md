# Phase 1 Final Report

Frozen on 2026-05-06.

## Executive Summary

Phase 1 built and exercised a local-plasticity research harness for frozen-base-model adaptation. The system evaluates candidate adapter updates old-vs-new, checks target, holdout, and regression splits, commits only acceptable candidates, and preserves rollback state through checkpoint ledgers.

The result is a working ladder from deterministic fake adapters through real local LoRA runs on SmolLM2-135M-Instruct, including symbolic contrastive tasks and pytest-scored coding tasks.

## Key Claim

Replay LoRA preserved regression behavior with almost the same target/holdout improvement as naive LoRA, while naive LoRA was rejected for regression damage in most runs.

Across the latest aggregate comparison, `naive_lora` averaged target delta `0.965` and holdout delta `0.965`, but regression delta `-0.373` and was rejected for `regression_drop_exceeded` in 17 of 19 candidate evaluations. `replay_lora` averaged target delta `0.963`, holdout delta `0.963`, and regression delta `0.000`, with 18 of 18 candidates eligible and 15 selected.

## Experiment Ladder

| Stage | Purpose | Main artifact | Outcome |
|---|---|---|---|
| Fake harness | Prove old-vs-new eval, accept/reject, checkpoint commit, and rollback without model downloads. | `configs/phase1_toy.yaml` | Candidate selection and rollback are testable and deterministic. |
| Real LoRA smoke | Exercise optional PEFT/LoRA training locally with adapters saved separately. | `configs/phase1_lora_replay_fast_demo.yaml` | First accepted real replay LoRA candidate on SmolLM2. |
| Symbolic contrastive | Stress near-conflicting transformations. | `configs/phase1_lora_symbolic_contrastive.yaml` | Replay LoRA selected across contrastive seeds; regression preserved. |
| Coding pytest | Move from exact string scores to behavioral function tests. | `configs/phase1_lora_coding_contrastive_pytest.yaml` | Replay LoRA selected across coding pytest seeds; regression preserved. |
| Tiny repo pytest | Evaluate function edits against a miniature repo-style benchmark. | `configs/phase1_lora_tiny_repo_pytest.yaml` | Replay LoRA selected for seeds 1, 2, and 3; naive rejected for regression damage. |

## Fake Harness

The fake harness established the Phase 1 protocol before any real model training:

- `Task` and `EvalResult` track split, family, old/new outputs, scores, improvements, regressions, and diagnostics.
- Fake candidate generators simulate target-only learning and replay-protected learning.
- Fake adapter rules cover memorization, pattern generalization, noisy generalization, interference, replay protection, and capacity pressure.
- Tests cover accept, reject, rollback, candidate selection, family regressions, and report diagnostics.

This stage matters because it separated the protocol from model quality. The experiment can fail a candidate for the right reason even when the model is fake.

## Real LoRA Smoke

The real LoRA path uses `PEFTLoRATrainer` behind the optional `train` extra. The base model remains frozen, adapters are saved under candidate checkpoint directories, and adapters are not merged into the base model.

Smoke configs use local files only, CPU-safe budgets, small LoRA rank, capped training examples, capped replay examples, capped eval examples, and `max_steps` to keep runs manageable.

Important result: the harness accepted a real replay LoRA candidate while preserving the same old-vs-new evaluation, checkpoint ledger, rollback, and report system used by fake experiments.

## Symbolic Contrastive

The symbolic contrastive benchmark creates target transformations like uppercase, reverse, and prefixing, then evaluates near-conflicting regression families such as `do_not_uppercase`, literal preservation, and prefix removal.

This benchmark showed the intended contrast: target-only updates can over-apply transformations and damage regression-like inputs, while replay-protected updates preserve protected behavior.

## Coding Pytest

The coding pytest stage added behavioral evaluation for generated Python function strings. Each task supplies `function_name`, `test_code`, and timeout metadata. The evaluator writes the generated function into a temporary test module and runs pytest in a subprocess.

This makes Phase 1 less dependent on exact formatting and more aligned with coding correctness, while keeping normalized exact-match available as a simpler evaluator.

## Tiny Repo Pytest

The tiny repo benchmark pairs `benchmarks/tiny_repo/` with function-level tasks in `data/benchmarks/tiny_repo_coding/`. Target families cover string normalization, invoice/VAT-like validation, and small math utility fixes. Regression families cover unchanged similar functions, different transformations, and literal/code-format preservation.

### Tiny Repo Seed Results

| Run | Seed | Candidate | Decision | Target delta | Holdout delta | Regression delta | Reject reason |
|---|---:|---|---|---:|---:|---:|---|
| `tiny_repo_seed_1` | 1 | `naive_lora` | rejected | 1.000 | 1.000 | -0.333 | `regression_drop_exceeded` |
| `tiny_repo_seed_1` | 1 | `replay_lora` | selected | 1.000 | 1.000 | 0.000 |  |
| `tiny_repo_seed_2` | 2 | `naive_lora` | rejected | 1.000 | 1.000 | -0.333 | `regression_drop_exceeded` |
| `tiny_repo_seed_2` | 2 | `replay_lora` | selected | 1.000 | 1.000 | 0.000 |  |
| `tiny_repo_seed_3` | 3 | `naive_lora` | rejected | 1.000 | 1.000 | -0.333 | `regression_drop_exceeded` |
| `tiny_repo_seed_3` | 3 | `replay_lora` | selected | 1.000 | 1.000 | 0.000 |  |

## Aggregate Candidate Comparison

Latest aggregate source: `reports/phase1_compare.md`.

| Candidate type | Runs | Eligible | Selected | Accepted rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Min regression | Max regression | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `naive_lora` | 19 | 2 | 2 | 0.105 | 0.105 | 0.965 | 0.965 | -0.373 | -0.500 | 0.000 | `regression_drop_exceeded=17` |
| `replay_lora` | 18 | 18 | 15 | 1.000 | 0.833 | 0.963 | 0.963 | 0.000 | 0.000 | 0.000 |  |

Interpretation: `naive_lora` learned aggressively but was not safe under the Phase 1 acceptance rules. `replay_lora` gave essentially the same target and holdout gains while avoiding measured regression damage.

## Limitations

- The benchmarks are intentionally small and should be treated as protocol validation, not broad model capability evidence.
- Several results use deterministic fake or rule-assisted adapter behavior, so fake-harness outcomes are not evidence of real gradient learning.
- CPU LoRA runs are slow and use very small budgets: rank 2, batch size 1, one epoch, and `max_steps` caps.
- Pytest scoring is behavioral but narrow; each task only tests the provided examples.
- The old-vs-new scoring is strict and can overstate improvement when the old model returns prompts or malformed code.
- The current replay mechanism protects sampled regression examples, not an open-ended distribution.

## Next Steps

1. Expand real coding benchmarks with more diverse functions and hidden pytest cases.
2. Add repeated-seed statistical summaries with confidence intervals.
3. Add replay selection strategies instead of fixed replay examples.
4. Add qualitative error reports for failed generated functions.
5. Track experience/outcome JSONL as Phase 2 annotation data.
6. Add promotion criteria only after Phase 1 local plasticity remains stable on larger benchmarks.

