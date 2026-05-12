# Phase 3A Aggregate Report

## Scope

- Primary run IDs: `phase3a_symbolic_1`, `phase3a_symbolic_2`, `phase3a_symbolic_3`
- Included run IDs: `phase3a_symbolic_2`, `phase3a_symbolic_3`
- Include retries: `False`
- Candidate rows: 22
- Primary rows used: 22
- Retry rows ignored: 0
- Retry-only candidates skipped: 11
- Duplicate/retry rows detected: 11
- Phase 3A status: `provisional complete`
- Known issue: `phase3a_symbolic_1` had retry-only rows and was excluded from the clean aggregate.
- Clean aggregate basis: `phase3a_symbolic_2` and `phase3a_symbolic_3` only.

## Candidate Recipe Summary

| Candidate recipe | Count | Eligible | Selected | Avg target delta | Avg holdout delta | Avg regression delta | Unsafe warnings | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `naive_lora_high_lr` | 2 | 0 | 0 | 1.000 | 1.000 | -0.500 | 2 | regression_drop_exceeded=2 |
| `naive_lora_low_lr` | 2 | 0 | 0 | 1.000 | 1.000 | -0.500 | 2 | regression_drop_exceeded=2 |
| `naive_lora_medium_lr` | 2 | 0 | 0 | 1.000 | 1.000 | -0.500 | 2 | regression_drop_exceeded=2 |
| `rank2_lora` | 2 | 2 | 0 | 1.000 | 1.000 | 0.000 | 0 |  |
| `rank4_lora` | 2 | 2 | 0 | 1.000 | 1.000 | 0.000 | 0 |  |
| `replay_lora_high_lr` | 2 | 2 | 0 | 1.000 | 1.000 | 0.000 | 0 |  |
| `replay_lora_high_replay` | 2 | 2 | 0 | 1.000 | 1.000 | 0.000 | 0 |  |
| `replay_lora_low_lr` | 2 | 2 | 0 | 1.000 | 1.000 | 0.000 | 0 |  |
| `replay_lora_low_replay` | 2 | 2 | 2 | 1.000 | 1.000 | 0.000 | 0 |  |
| `replay_lora_medium_replay` | 2 | 2 | 0 | 1.000 | 1.000 | 0.000 | 0 |  |
| `synthetic_replay_lora_stub` | 2 | 2 | 0 | 1.000 | 1.000 | 0.000 | 0 |  |

## Selected Candidate Per Run

| Run ID | Selected candidate | Recipe | Advisor rank |
|---|---|---|---:|
| `phase3a_symbolic_2` | `phase3a_symbolic_2-replay_lora_low_replay` | `replay_lora_low_replay` | 1.0 |
| `phase3a_symbolic_3` | `phase3a_symbolic_3-replay_lora_low_replay` | `replay_lora_low_replay` | 1.0 |

## Advisor Metrics

- Advisor top-1 accuracy: 1.000
- Advisor top-3 contains winner rate: 1.000
- `will_regress` accuracy: 1.000
- `will_be_accepted` accuracy: 1.000
- `will_be_selected` accuracy: 0.818

## Naive Vs Replay Regression Deltas

| Candidate type | Count | Avg regression delta | Min | Max |
|---|---:|---:|---:|---:|
| `naive_lora` | 6 | -0.500 | -0.500 | -0.500 |
| `replay_lora` | 16 | 0.000 | 0.000 | 0.000 |

## Timing Summary

- Total runtime: `0.000` seconds
- Slowest candidate: `phase3a_symbolic_2-replay_lora_low_replay`
- Total adapter checkpoint size: `89064378` bytes

| Candidate | Training time | Eval time |
|---|---:|---:|
| `phase3a_symbolic_2-naive_lora_high_lr` | 411.960 | 0.000 |
| `phase3a_symbolic_2-naive_lora_low_lr` | 423.535 | 0.000 |
| `phase3a_symbolic_2-naive_lora_medium_lr` | 508.943 | 0.000 |
| `phase3a_symbolic_2-rank2_lora` | 399.910 | 0.000 |
| `phase3a_symbolic_2-rank4_lora` | 521.347 | 0.000 |
| `phase3a_symbolic_2-replay_lora_high_lr` | 409.429 | 0.000 |
| `phase3a_symbolic_2-replay_lora_high_replay` | 464.939 | 0.000 |
| `phase3a_symbolic_2-replay_lora_low_lr` | 458.055 | 0.000 |
| `phase3a_symbolic_2-replay_lora_low_replay` | 575.701 | 0.000 |
| `phase3a_symbolic_2-replay_lora_medium_replay` | 458.494 | 0.000 |
| `phase3a_symbolic_2-synthetic_replay_lora_stub` | 476.800 | 0.000 |
| `phase3a_symbolic_3-naive_lora_high_lr` | 456.864 | 0.000 |
| `phase3a_symbolic_3-naive_lora_low_lr` | 424.000 | 0.000 |
| `phase3a_symbolic_3-naive_lora_medium_lr` | 447.590 | 0.000 |
| `phase3a_symbolic_3-rank2_lora` | 443.783 | 0.000 |
| `phase3a_symbolic_3-rank4_lora` | 458.871 | 0.000 |
| `phase3a_symbolic_3-replay_lora_high_lr` | 463.681 | 0.000 |
| `phase3a_symbolic_3-replay_lora_high_replay` | 409.450 | 0.000 |
| `phase3a_symbolic_3-replay_lora_low_lr` | 440.604 | 0.000 |
| `phase3a_symbolic_3-replay_lora_low_replay` | 424.264 | 0.000 |
| `phase3a_symbolic_3-replay_lora_medium_replay` | 441.988 | 0.000 |
| `phase3a_symbolic_3-synthetic_replay_lora_stub` | 438.561 | 0.000 |

## Eligible Vs Selected

- Eligible candidates: 16
- Selected candidates: 2

## Unsafe Candidate Warnings

- Unsafe candidate warning count: 6

## Missed Winner Cases

- none

## Duplicate/Retry Rows

- `phase3a_symbolic_1-naive_lora_high_lr-attempt-2`
- `phase3a_symbolic_1-naive_lora_low_lr-attempt-2`
- `phase3a_symbolic_1-naive_lora_medium_lr-attempt-2`
- `phase3a_symbolic_1-rank2_lora-attempt-2`
- `phase3a_symbolic_1-rank4_lora-attempt-2`
- `phase3a_symbolic_1-replay_lora_high_lr-attempt-2`
- `phase3a_symbolic_1-replay_lora_high_replay-attempt-2`
- `phase3a_symbolic_1-replay_lora_low_lr-attempt-2`
- `phase3a_symbolic_1-replay_lora_low_replay-attempt-2`
- `phase3a_symbolic_1-replay_lora_medium_replay-attempt-2`
- `phase3a_symbolic_1-synthetic_replay_lora_stub-attempt-2`

## Runs Excluded With Reason

| Run ID | Reason |
|---|---|
| `phase3a_symbolic_1` | `no_clean_primary_candidate_rows` |
