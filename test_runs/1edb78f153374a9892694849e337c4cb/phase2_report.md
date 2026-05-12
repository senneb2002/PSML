# Phase 2A Outcome Analysis

Phase 2A analyzes Phase 1 candidate outcomes offline. It does not train a learned annotator.

## Dataset Summary

- Candidate outcomes: 4
- Runs: 2
- Benchmarks represented: `tiny_repo_coding`
- Candidate types: `naive_lora`, `replay_lora`
- Accepted / rejected: 2 / 2
- Selected / not selected: 2 / 2

## Candidate-Type Stats

| Candidate type | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `naive_lora` | 2 | 0.000 | 0.000 | 1.000 | 1.000 | -0.250 | regression_drop_exceeded=2 |
| `replay_lora` | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |  |

## Candidate Recipe Stats

| Candidate recipe | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `naive_lora_high_lr` | 2 | 0.000 | 0.000 | 1.000 | 1.000 | -0.250 | regression_drop_exceeded=2 |
| `replay_lora_medium_replay` | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |  |

## Diversity Group Stats

### Learning Rate Bucket

| Learning rate bucket | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `high` | 2 | 0.000 | 0.000 | 1.000 | 1.000 | -0.250 | regression_drop_exceeded=2 |
| `medium` | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |  |

### Replay Count Bucket

| Replay count bucket | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `medium` | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |  |
| `none` | 2 | 0.000 | 0.000 | 1.000 | 1.000 | -0.250 | regression_drop_exceeded=2 |

### LoRA Rank

| LoRA rank | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `2` | 4 | 0.500 | 0.500 | 1.000 | 1.000 | -0.125 | regression_drop_exceeded=2 |

### LoRA Rank Bucket

| LoRA rank bucket | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `rank2` | 4 | 0.500 | 0.500 | 1.000 | 1.000 | -0.125 | regression_drop_exceeded=2 |

### Benchmark

| Benchmark | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `tiny_repo_coding` | 4 | 0.500 | 0.500 | 1.000 | 1.000 | -0.125 | regression_drop_exceeded=2 |

## Task And Candidate-Set Context Features

| Candidate recipe | Count | Avg target/regression overlap | Avg replay target coverage | Avg replay regression coverage | Avg replay quality | Avg candidates/run |
|---|---:|---:|---:|---:|---:|---:|
| `naive_lora_high_lr` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `replay_lora_medium_replay` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Benchmark Balance

| Benchmark | Count | Percentage of total | Warning |
|---|---:|---:|---|
| `tiny_repo_coding` | 4 | 1.000 | exceeds 50% |

Warning: benchmark imbalance detected for `tiny_repo_coding`.

Suggested next benchmark to run: `symbolic_contrastive`.

## Simple Predictive Baselines

| Baseline | Evaluated runs | Selected matches | Selection accuracy | Avg target delta | Avg holdout delta | Avg regression delta |
|---|---:|---:|---:|---:|---:|---:|
| always choose replay_lora | 2 | 2 | 1.000 | 1.000 | 1.000 | 0.000 |
| always choose naive_lora | 2 | 0 | 0.000 | 1.000 | 1.000 | -0.250 |
| choose candidate with most replay examples | 2 | 2 | 1.000 | 1.000 | 1.000 | 0.000 |
| choose candidate with highest prior acceptance rate by candidate type | 2 | 2 | 1.000 | 1.000 | 1.000 | 0.000 |

## Label Targets For Future Learned Annotator

| Label | Positive | Negative | Positive rate |
|---|---:|---:|---:|
| `will_improve_target` | 4 | 0 | 1.000 |
| `will_generalize_holdout` | 4 | 0 | 1.000 |
| `will_regress` | 2 | 2 | 0.500 |
| `will_be_accepted` | 2 | 2 | 0.500 |
| `will_be_selected` | 2 | 2 | 0.500 |

## Data-Quality Warnings

- too few examples: fewer than 50 candidate outcomes
- benchmark leakage: one benchmark dominates more than half of the rows
- class imbalance: not detected for accepted/selected labels
