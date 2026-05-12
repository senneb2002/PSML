# Phase 2A Outcome Analysis

Phase 2A analyzes Phase 1 candidate outcomes offline. It does not train a learned annotator.

## Dataset Summary

- Candidate outcomes: 324
- Runs: 21
- Benchmarks represented: `coding_contrastive`, `symbolic_contrastive`, `tasks`, `tiny_repo_coding`, `toy_tasks`
- Candidate types: `naive_lora`, `replay_lora`
- Accepted / rejected: 187 / 137
- Selected / not selected: 132 / 192

## Candidate-Type Stats

| Candidate type | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `naive_lora` | 168 | 0.286 | 0.286 | 0.951 | 0.948 | -0.304 | regression_drop_exceeded=112, target_delta_below_threshold=8, timed_out=8 |
| `replay_lora` | 156 | 0.891 | 0.538 | 0.946 | 0.946 | 0.001 | regression_drop_exceeded=1, target_delta_below_threshold=8, timed_out=8 |

## Candidate Recipe Stats

| Candidate recipe | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `naive_lora` | 16 | 0.250 | 0.250 | 1.000 | 1.000 | -0.438 | regression_drop_exceeded=12, timed_out=4 |
| `naive_lora_high_lr` | 12 | 0.000 | 0.000 | 1.000 | 1.000 | -0.479 | regression_drop_exceeded=12 |
| `naive_lora_low_lr` | 12 | 0.000 | 0.000 | 0.986 | 0.944 | -0.438 | regression_drop_exceeded=12 |
| `rank2_lora` | 9 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 |  |
| `rank4_lora` | 9 | 1.000 | 0.000 | 1.000 | 0.981 | 0.000 |  |
| `replay_lora` | 12 | 0.667 | 0.667 | 1.000 | 1.000 | 0.000 | timed_out=4 |
| `replay_lora_high_lr` | 12 | 0.917 | 0.000 | 0.958 | 1.000 | -0.010 | regression_drop_exceeded=1 |
| `replay_lora_high_replay` | 9 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 |  |
| `replay_lora_low_lr` | 9 | 1.000 | 0.000 | 1.000 | 0.963 | 0.000 |  |
| `replay_lora_low_replay` | 12 | 1.000 | 1.000 | 1.000 | 1.000 | 0.021 |  |
| `unknown` | 212 | 0.547 | 0.509 | 0.925 | 0.925 | -0.156 | regression_drop_exceeded=76, target_delta_below_threshold=16, timed_out=8 |

## Diversity Group Stats

### Learning Rate Bucket

| Learning rate bucket | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `high` | 52 | 0.442 | 0.231 | 0.990 | 1.000 | -0.248 | regression_drop_exceeded=25, timed_out=8 |
| `low` | 21 | 0.429 | 0.000 | 0.992 | 0.952 | -0.250 | regression_drop_exceeded=12 |
| `medium` | 39 | 1.000 | 0.308 | 1.000 | 0.996 | 0.006 |  |
| `unknown` | 212 | 0.547 | 0.509 | 0.925 | 0.925 | -0.156 | regression_drop_exceeded=76, target_delta_below_threshold=16, timed_out=8 |

### Replay Count Bucket

| Replay count bucket | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `low` | 63 | 0.873 | 0.762 | 0.937 | 0.937 | 0.004 | target_delta_below_threshold=4, timed_out=4 |
| `medium` | 45 | 0.978 | 0.000 | 0.989 | 0.989 | -0.003 | regression_drop_exceeded=1 |
| `none` | 96 | 0.250 | 0.250 | 0.957 | 0.951 | -0.323 | regression_drop_exceeded=68, target_delta_below_threshold=4, timed_out=4 |
| `unknown` | 120 | 0.533 | 0.500 | 0.933 | 0.933 | -0.167 | regression_drop_exceeded=44, target_delta_below_threshold=8, timed_out=8 |

### LoRA Rank

| LoRA rank | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `2` | 83 | 0.651 | 0.193 | 0.992 | 0.988 | -0.179 | regression_drop_exceeded=29 |
| `4` | 29 | 0.586 | 0.276 | 1.000 | 0.994 | -0.103 | regression_drop_exceeded=8, timed_out=8 |
| `unknown` | 212 | 0.547 | 0.509 | 0.925 | 0.925 | -0.156 | regression_drop_exceeded=76, target_delta_below_threshold=16, timed_out=8 |

### LoRA Rank Bucket

| LoRA rank bucket | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `rank2` | 60 | 0.633 | 0.200 | 0.989 | 0.983 | -0.181 | regression_drop_exceeded=22 |
| `rank4` | 21 | 0.571 | 0.286 | 1.000 | 0.992 | -0.107 | regression_drop_exceeded=6, timed_out=6 |
| `unknown` | 243 | 0.564 | 0.469 | 0.934 | 0.934 | -0.155 | regression_drop_exceeded=85, target_delta_below_threshold=16, timed_out=10 |

### Benchmark

| Benchmark | Count | Acceptance rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| `coding_contrastive` | 28 | 0.714 | 0.143 | 0.994 | 0.994 | -0.134 | regression_drop_exceeded=8 |
| `symbolic_contrastive` | 28 | 0.714 | 0.143 | 1.000 | 1.000 | -0.143 | regression_drop_exceeded=8 |
| `tasks` | 16 | 0.500 | 0.500 | 1.000 | 1.000 | -0.500 | regression_drop_exceeded=8 |
| `tiny_repo_coding` | 28 | 0.679 | 0.143 | 0.982 | 0.964 | -0.112 | regression_drop_exceeded=9 |
| `toy_tasks` | 224 | 0.536 | 0.500 | 0.929 | 0.929 | -0.143 | regression_drop_exceeded=80, target_delta_below_threshold=16, timed_out=16 |

## Benchmark Balance

| Benchmark | Count | Percentage of total | Warning |
|---|---:|---:|---|
| `coding_contrastive` | 28 | 0.086 |  |
| `symbolic_contrastive` | 28 | 0.086 |  |
| `tasks` | 16 | 0.049 |  |
| `tiny_repo_coding` | 28 | 0.086 |  |
| `toy_tasks` | 224 | 0.691 | exceeds 50% |

Warning: benchmark imbalance detected for `toy_tasks`.

Suggested next benchmark to run: `tasks`.

## Simple Predictive Baselines

| Baseline | Evaluated runs | Selected matches | Selection accuracy | Avg target delta | Avg holdout delta | Avg regression delta |
|---|---:|---:|---:|---:|---:|---:|
| always choose replay_lora | 17 | 16 | 0.941 | 1.000 | 1.000 | 0.015 |
| always choose naive_lora | 21 | 3 | 0.143 | 0.992 | 1.000 | -0.417 |
| choose candidate with most replay examples | 21 | 6 | 0.286 | 1.000 | 0.984 | -0.048 |
| choose candidate with highest prior acceptance rate by candidate type | 21 | 6 | 0.286 | 1.000 | 0.984 | -0.048 |

## Label Targets For Future Learned Annotator

| Label | Positive | Negative | Positive rate |
|---|---:|---:|---:|
| `will_improve_target` | 308 | 16 | 0.951 |
| `will_generalize_holdout` | 308 | 16 | 0.951 |
| `will_regress` | 161 | 163 | 0.497 |
| `will_be_accepted` | 187 | 137 | 0.577 |
| `will_be_selected` | 132 | 192 | 0.407 |

## Data-Quality Warnings

- benchmark leakage: one benchmark dominates more than half of the rows
- repeated synthetic tasks: duplicate candidates or toy benchmark rows are present
- class imbalance: not detected for accepted/selected labels
