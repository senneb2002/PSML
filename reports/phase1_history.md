# Phase 1 Run History

## Runs

| Run ID | Timestamp | Mode | Starting checkpoint | Selected candidate | Decision | Target score/delta | Holdout score/delta | Regression score/delta | Final active checkpoint | Rollback | Reject reason |
|---|---|---|---|---|---|---:|---:|---:|---|---:|---|
| `phase1_toy` | 2026-05-05T14:55:12.367977 | fresh | `base-fake-adapter` | `phase1_toy-target-with-replay-attempt-5` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `phase1_toy-target-with-replay-attempt-5` | False | unknown |
| `phase1_lora_fast_demo` | 2026-05-05T16:28:18.726854 | fresh | `local-lora-base` | `unknown` | reject | 1.000/1.000 | 1.000/1.000 | 0.500/-0.500 | `local-lora-base` | True | regression_drop_exceeded |
| `phase1_lora_replay_fast_demo` | 2026-05-05T18:38:54.545076 | fresh | `local-lora-base` | `phase1_lora_replay_fast_demo-replay_lora-attempt-2` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `phase1_lora_replay_fast_demo-replay_lora-attempt-2` | False | unknown |
| `replay_seed_1` | 2026-05-05T18:49:37.180661 | fresh | `local-lora-base` | `replay_seed_1-replay_lora` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `replay_seed_1-replay_lora` | False | unknown |
| `replay_seed_2` | 2026-05-05T18:53:51.719120 | fresh | `local-lora-base` | `replay_seed_2-replay_lora` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `replay_seed_2-replay_lora` | False | unknown |
| `replay_seed_3` | 2026-05-05T18:58:14.788088 | fresh | `local-lora-base` | `replay_seed_3-replay_lora` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `replay_seed_3-replay_lora` | False | unknown |
| `phase1_lora_symbolic_small` | 2026-05-05T19:44:54.719098 | fresh | `local-lora-base` | `phase1_lora_symbolic_small-naive_lora` | accept | 0.667/0.667 | 0.667/0.667 | 1.000/0.000 | `phase1_lora_symbolic_small-naive_lora` | False | unknown |
| `phase1_lora_symbolic_regression_stress` | 2026-05-05T20:10:33.384553 | fresh | `local-lora-base` | `phase1_lora_symbolic_regression_stress-naive_lora` | accept | 0.667/0.667 | 0.667/0.667 | 1.000/0.000 | `phase1_lora_symbolic_regression_stress-naive_lora` | False | unknown |
| `phase1_lora_symbolic_contrastive` | 2026-05-05T20:37:47.401215 | fresh | `local-lora-base` | `phase1_lora_symbolic_contrastive-replay_lora` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `phase1_lora_symbolic_contrastive-replay_lora` | False | unknown |
| `contrastive_seed_1` | 2026-05-05T23:56:46.334658 | fresh | `local-lora-base` | `contrastive_seed_1-replay_lora` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `contrastive_seed_1-replay_lora` | False | unknown |
| `contrastive_seed_2` | 2026-05-06T00:08:34.987128 | fresh | `local-lora-base` | `contrastive_seed_2-replay_lora` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `contrastive_seed_2-replay_lora` | False | unknown |
| `contrastive_seed_3` | 2026-05-06T00:20:13.488531 | fresh | `local-lora-base` | `contrastive_seed_3-replay_lora` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `contrastive_seed_3-replay_lora` | False | unknown |
| `phase1_lora_coding_contrastive` | 2026-05-06T14:36:23.895517 | fresh | `local-lora-base` | `phase1_lora_coding_contrastive-replay_lora` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `phase1_lora_coding_contrastive-replay_lora` | False | unknown |

## Timeline

### Accepted Updates

- `phase1_toy` accepted `phase1_toy-target-with-replay-attempt-5` from `base-fake-adapter` -> `phase1_toy-target-with-replay-attempt-5`.
- `phase1_lora_replay_fast_demo` accepted `phase1_lora_replay_fast_demo-replay_lora-attempt-2` from `local-lora-base` -> `phase1_lora_replay_fast_demo-replay_lora-attempt-2`.
- `replay_seed_1` accepted `replay_seed_1-replay_lora` from `local-lora-base` -> `replay_seed_1-replay_lora`.
- `replay_seed_2` accepted `replay_seed_2-replay_lora` from `local-lora-base` -> `replay_seed_2-replay_lora`.
- `replay_seed_3` accepted `replay_seed_3-replay_lora` from `local-lora-base` -> `replay_seed_3-replay_lora`.
- `phase1_lora_symbolic_small` accepted `phase1_lora_symbolic_small-naive_lora` from `local-lora-base` -> `phase1_lora_symbolic_small-naive_lora`.
- `phase1_lora_symbolic_regression_stress` accepted `phase1_lora_symbolic_regression_stress-naive_lora` from `local-lora-base` -> `phase1_lora_symbolic_regression_stress-naive_lora`.
- `phase1_lora_symbolic_contrastive` accepted `phase1_lora_symbolic_contrastive-replay_lora` from `local-lora-base` -> `phase1_lora_symbolic_contrastive-replay_lora`.
- `contrastive_seed_1` accepted `contrastive_seed_1-replay_lora` from `local-lora-base` -> `contrastive_seed_1-replay_lora`.
- `contrastive_seed_2` accepted `contrastive_seed_2-replay_lora` from `local-lora-base` -> `contrastive_seed_2-replay_lora`.
- `contrastive_seed_3` accepted `contrastive_seed_3-replay_lora` from `local-lora-base` -> `contrastive_seed_3-replay_lora`.
- `phase1_lora_coding_contrastive` accepted `phase1_lora_coding_contrastive-replay_lora` from `local-lora-base` -> `phase1_lora_coding_contrastive-replay_lora`.

### Rejected Updates

- `phase1_lora_fast_demo` rejected `phase1_lora_fast_demo-naive_lora` because regression_drop_exceeded; active stayed `local-lora-base`.

### Candidate Budget Summary

| Run ID | Candidate | Training selection | Train examples | Replay examples | Optimizer steps | Train runtime | Train loss | Trainable params | Adapter size | Target delta | Holdout delta | Regression delta | Decision | Reject reason | Active checkpoint after decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `phase1_lora_replay_fast_demo` | `phase1_lora_replay_fast_demo-naive_lora-attempt-2` | target_only | 2 | 0 | 2 | 94.096 | 5.851 | 115200 | 4006487 | 1.000 | 1.000 | -0.500 | reject | regression_drop_exceeded | `phase1_lora_replay_fast_demo-replay_lora-attempt-2` |
| `phase1_lora_replay_fast_demo` | `phase1_lora_replay_fast_demo-replay_lora-attempt-2` | target_plus_replay | 2 | 2 | 2 | 93.731 | 5.612 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | accept |  | `phase1_lora_replay_fast_demo-replay_lora-attempt-2` |
| `replay_seed_1` | `replay_seed_1-naive_lora` | target_only | 2 | 0 | 2 | 101.582 | 5.868 | 115200 | 4006487 | 1.000 | 1.000 | -0.500 | reject | regression_drop_exceeded | `replay_seed_1-replay_lora` |
| `replay_seed_1` | `replay_seed_1-replay_lora` | target_plus_replay | 2 | 2 | 2 | 122.513 | 5.612 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | accept |  | `replay_seed_1-replay_lora` |
| `replay_seed_2` | `replay_seed_2-naive_lora` | target_only | 2 | 0 | 2 | 129.027 | 5.844 | 115200 | 4006487 | 1.000 | 1.000 | -0.500 | reject | regression_drop_exceeded | `replay_seed_2-replay_lora` |
| `replay_seed_2` | `replay_seed_2-replay_lora` | target_plus_replay | 2 | 2 | 2 | 118.472 | 5.612 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | accept |  | `replay_seed_2-replay_lora` |
| `replay_seed_3` | `replay_seed_3-naive_lora` | target_only | 2 | 0 | 2 | 130.226 | 5.853 | 115200 | 4006487 | 1.000 | 1.000 | -0.500 | reject | regression_drop_exceeded | `replay_seed_3-replay_lora` |
| `replay_seed_3` | `replay_seed_3-replay_lora` | target_plus_replay | 2 | 2 | 2 | 124.078 | 5.612 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | accept |  | `replay_seed_3-replay_lora` |
| `phase1_lora_symbolic_small` | `phase1_lora_symbolic_small-naive_lora` | target_only | 12 | 0 | 8 | 438.975 | 5.426 | 115200 | 4006487 | 0.667 | 0.667 | 0.000 | accept |  | `phase1_lora_symbolic_small-naive_lora` |
| `phase1_lora_symbolic_small` | `phase1_lora_symbolic_small-replay_lora` | target_plus_replay | 12 | 12 | 8 | 342.715 | 5.366 | 115200 | 4006487 | 0.667 | 0.667 | 0.000 | accept |  | `phase1_lora_symbolic_small-naive_lora` |
| `phase1_lora_symbolic_regression_stress` | `phase1_lora_symbolic_regression_stress-naive_lora` | target_only | 12 | 0 | 8 | 332.594 | 5.386 | 115200 | 4006487 | 0.667 | 0.667 | 0.000 | accept |  | `phase1_lora_symbolic_regression_stress-naive_lora` |
| `phase1_lora_symbolic_regression_stress` | `phase1_lora_symbolic_regression_stress-replay_lora` | target_plus_replay | 12 | 12 | 8 | 323.069 | 5.366 | 115200 | 4006487 | 0.667 | 0.667 | 0.000 | accept |  | `phase1_lora_symbolic_regression_stress-naive_lora` |
| `phase1_lora_symbolic_contrastive` | `phase1_lora_symbolic_contrastive-naive_lora` | target_only | 12 | 0 | 8 | 415.487 | 5.246 | 115200 | 4006487 | 1.000 | 1.000 | -0.500 | reject | regression_drop_exceeded | `phase1_lora_symbolic_contrastive-replay_lora` |
| `phase1_lora_symbolic_contrastive` | `phase1_lora_symbolic_contrastive-replay_lora` | target_plus_replay | 12 | 12 | 8 | 414.440 | 5.327 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | accept |  | `phase1_lora_symbolic_contrastive-replay_lora` |
| `contrastive_seed_1` | `contrastive_seed_1-naive_lora` | target_only | 12 | 0 | 8 | 517.371 | 5.254 | 115200 | 4006487 | 1.000 | 1.000 | -0.500 | reject | regression_drop_exceeded | `contrastive_seed_1-replay_lora` |
| `contrastive_seed_1` | `contrastive_seed_1-replay_lora` | target_plus_replay | 12 | 12 | 8 | 491.838 | 5.327 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | accept |  | `contrastive_seed_1-replay_lora` |
| `contrastive_seed_2` | `contrastive_seed_2-naive_lora` | target_only | 12 | 0 | 8 | 352.944 | 5.247 | 115200 | 4006487 | 1.000 | 1.000 | -0.500 | reject | regression_drop_exceeded | `contrastive_seed_2-replay_lora` |
| `contrastive_seed_2` | `contrastive_seed_2-replay_lora` | target_plus_replay | 12 | 12 | 8 | 346.173 | 5.327 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | accept |  | `contrastive_seed_2-replay_lora` |
| `contrastive_seed_3` | `contrastive_seed_3-naive_lora` | target_only | 12 | 0 | 8 | 343.370 | 5.253 | 115200 | 4006487 | 1.000 | 1.000 | -0.500 | reject | regression_drop_exceeded | `contrastive_seed_3-replay_lora` |
| `contrastive_seed_3` | `contrastive_seed_3-replay_lora` | target_plus_replay | 12 | 12 | 8 | 348.730 | 5.327 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | accept |  | `contrastive_seed_3-replay_lora` |
| `phase1_lora_coding_contrastive` | `phase1_lora_coding_contrastive-naive_lora` | target_only | 12 | 0 | 8 | 687.094 | 2.179 | 115200 | 4006487 | 1.000 | 1.000 | -0.333 | reject | regression_drop_exceeded | `phase1_lora_coding_contrastive-replay_lora` |
| `phase1_lora_coding_contrastive` | `phase1_lora_coding_contrastive-replay_lora` | target_plus_replay | 12 | 9 | 8 | 635.319 | 2.613 | 115200 | 4006487 | 1.000 | 1.000 | 0.000 | accept |  | `phase1_lora_coding_contrastive-replay_lora` |

### Checkpoint Lineage

- `base-fake-adapter` -> `phase1_toy-target-with-replay-attempt-5` -> active `phase1_toy-target-with-replay-attempt-5`.
- `local-lora-base` -> rejected candidate -> active `local-lora-base`.
- `local-lora-base` -> `phase1_lora_replay_fast_demo-replay_lora-attempt-2` -> active `phase1_lora_replay_fast_demo-replay_lora-attempt-2`.
- `local-lora-base` -> `replay_seed_1-replay_lora` -> active `replay_seed_1-replay_lora`.
- `local-lora-base` -> `replay_seed_2-replay_lora` -> active `replay_seed_2-replay_lora`.
- `local-lora-base` -> `replay_seed_3-replay_lora` -> active `replay_seed_3-replay_lora`.
- `local-lora-base` -> `phase1_lora_symbolic_small-naive_lora` -> active `phase1_lora_symbolic_small-naive_lora`.
- `local-lora-base` -> `phase1_lora_symbolic_regression_stress-naive_lora` -> active `phase1_lora_symbolic_regression_stress-naive_lora`.
- `local-lora-base` -> `phase1_lora_symbolic_contrastive-replay_lora` -> active `phase1_lora_symbolic_contrastive-replay_lora`.
- `local-lora-base` -> `contrastive_seed_1-replay_lora` -> active `contrastive_seed_1-replay_lora`.
- `local-lora-base` -> `contrastive_seed_2-replay_lora` -> active `contrastive_seed_2-replay_lora`.
- `local-lora-base` -> `contrastive_seed_3-replay_lora` -> active `contrastive_seed_3-replay_lora`.
- `local-lora-base` -> `phase1_lora_coding_contrastive-replay_lora` -> active `phase1_lora_coding_contrastive-replay_lora`.

### Cumulative Target/Holdout/Regression Trend

| Step | Run ID | Target score | Holdout score | Regression score | Target delta | Holdout delta | Regression delta |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `phase1_toy` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 2 | `phase1_lora_fast_demo` | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | -0.500 |
| 3 | `phase1_lora_replay_fast_demo` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 4 | `replay_seed_1` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 5 | `replay_seed_2` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 6 | `replay_seed_3` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 7 | `phase1_lora_symbolic_small` | 0.667 | 0.667 | 1.000 | 0.667 | 0.667 | 0.000 |
| 8 | `phase1_lora_symbolic_regression_stress` | 0.667 | 0.667 | 1.000 | 0.667 | 0.667 | 0.000 |
| 9 | `phase1_lora_symbolic_contrastive` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 10 | `contrastive_seed_1` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 11 | `contrastive_seed_2` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 12 | `contrastive_seed_3` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 13 | `phase1_lora_coding_contrastive` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
