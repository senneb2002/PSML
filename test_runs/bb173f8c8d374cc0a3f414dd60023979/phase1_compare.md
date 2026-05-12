# Phase 1 Candidate Comparison

## Candidate Aggregates

| Canonical candidate type | Candidate IDs seen | Run IDs seen | Runs | Eligible | Selected | Accepted rate | Selection rate | Avg target delta | Avg holdout delta | Avg regression delta | Min target | Max target | Min holdout | Max holdout | Min regression | Max regression | Avg weighted score | Avg training time | Avg train loss | Avg trainable params | Avg adapter size | Timeouts | Reject reasons |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `naive_lora` | `naive_lora` | `compare-001`, `compare-002` | 2 | 0 | 0 | 0.000 | 0.000 | 0.900 | 0.600 | -0.750 | 0.800 | 1.000 | 0.200 | 1.000 | -1.000 | -0.500 | unknown | 11.000 | 5.500 | 100.000 | 1000.000 | 0 | regression_drop_exceeded=2 |
| `replay_lora` | `replay_lora` | `compare-001`, `compare-003` | 2 | 1 | 1 | 0.500 | 0.500 | 0.700 | 0.650 | 0.000 | 0.400 | 1.000 | 0.300 | 1.000 | 0.000 | 0.000 | unknown | 25.000 | 5.500 | 100.000 | 1200.000 | 1 | timed_out=1 |

## Runs

| Run ID | Seed | Selected candidate | Decision | Target delta | Holdout delta | Regression delta | Active checkpoint |
|---|---:|---|---|---:|---:|---:|---|
| `compare-001` | 1.000 | `replay_lora` | accept | 1.000 | 1.000 | 0.000 | `replay_lora` |
| `compare-002` | 2.000 | `unknown` | reject | 0.800 | 0.200 | -1.000 | `base` |
| `compare-003` | 3.000 | `unknown` | reject | 0.400 | 0.300 | 0.000 | `replay_lora` |

## Interpretation

- Safest candidate: `replay_lora` with average regression delta 0.000.
- Most aggressive learner: `naive_lora` with average target delta 0.900.
- Replay LoRA is currently preferred based on acceptance rate and regression preservation.
- Data scale: tiny/demo data; interpret trends accordingly.
