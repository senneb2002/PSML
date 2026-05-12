# Phase 3A Aggregate Report

## Scope

- Primary run IDs: `phase3a_symbolic_1`, `phase3a_symbolic_2`, `phase3a_symbolic_3`
- Included run IDs: `phase3a_symbolic_1`, `phase3a_symbolic_2`, `phase3a_symbolic_3`
- Include retries: `False`
- Candidate rows: 6
- Primary rows used: 6
- Retry rows ignored: 1
- Retry-only candidates skipped: 0
- Duplicate/retry rows detected: 1
- Phase 3A status: `provisional complete`
- Known issue: `phase3a_symbolic_1` had retry-only rows and was excluded from the clean aggregate.
- Clean aggregate basis: `phase3a_symbolic_2` and `phase3a_symbolic_3` only.
- Warning: retry rows ignored for run=phase3a_symbolic_1 recipe=naive_lora_high_lr because clean primary row is available

## Candidate Recipe Summary

| Candidate recipe | Count | Eligible | Selected | Avg target delta | Avg holdout delta | Avg regression delta | Unsafe warnings | Reject reasons |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `naive_lora_high_lr` | 1 | 0 | 0 | 0.200 | 0.100 | -0.200 | 1 | regression_drop_exceeded=1 |
| `naive_lora_low_lr` | 2 | 0 | 0 | 0.200 | 0.100 | -0.100 | 1 | regression_drop_exceeded=1 |
| `rank4_lora` | 1 | 1 | 1 | 0.200 | 0.100 | 0.000 | 0 |  |
| `replay_lora_high_replay` | 1 | 1 | 1 | 0.200 | 0.100 | 0.000 | 0 |  |
| `replay_lora_low_replay` | 1 | 1 | 1 | 0.200 | 0.100 | 0.000 | 0 |  |

## Selected Candidate Per Run

| Run ID | Selected candidate | Recipe | Advisor rank |
|---|---|---|---:|
| `phase3a_symbolic_1` | `phase3a_symbolic_1-replay_lora_low_replay` | `replay_lora_low_replay` | 2.0 |
| `phase3a_symbolic_2` | `phase3a_symbolic_2-replay_lora_high_replay` | `replay_lora_high_replay` | 1.0 |
| `phase3a_symbolic_3` | `phase3a_symbolic_3-rank4_lora` | `rank4_lora` | 2.0 |

## Advisor Metrics

- Advisor top-1 accuracy: 0.333
- Advisor top-3 contains winner rate: 1.000
- `will_regress` accuracy: 1.000
- `will_be_accepted` accuracy: 1.000
- `will_be_selected` accuracy: 1.000

## Naive Vs Replay Regression Deltas

| Candidate type | Count | Avg regression delta | Min | Max |
|---|---:|---:|---:|---:|
| `naive_lora` | 3 | -0.133 | -0.200 | 0.000 |
| `replay_lora` | 3 | 0.000 | 0.000 | 0.000 |

## Timing Summary

- Total runtime: `0.000` seconds
- Slowest candidate: `phase3a_symbolic_1-naive_lora_high_lr`
- Total adapter checkpoint size: `0` bytes

| Candidate | Training time | Eval time |
|---|---:|---:|
| `phase3a_symbolic_1-naive_lora_high_lr` | 0.000 | 0.000 |
| `phase3a_symbolic_1-replay_lora_low_replay` | 0.000 | 0.000 |
| `phase3a_symbolic_2-naive_lora_low_lr` | 0.000 | 0.000 |
| `phase3a_symbolic_2-replay_lora_high_replay` | 0.000 | 0.000 |
| `phase3a_symbolic_3-naive_lora_low_lr` | 0.000 | 0.000 |
| `phase3a_symbolic_3-rank4_lora` | 0.000 | 0.000 |

## Eligible Vs Selected

- Eligible candidates: 3
- Selected candidates: 3

## Unsafe Candidate Warnings

- Unsafe candidate warning count: 2

## Missed Winner Cases

| Run ID | Advisor top | Top recipe | Selected | Selected recipe | Selected advisor rank |
|---|---|---|---|---|---:|
| `phase3a_symbolic_1` | `phase3a_symbolic_1-naive_lora_high_lr` | `naive_lora_high_lr` | `phase3a_symbolic_1-replay_lora_low_replay` | `replay_lora_low_replay` | 2.0 |
| `phase3a_symbolic_3` | `phase3a_symbolic_3-naive_lora_low_lr` | `naive_lora_low_lr` | `phase3a_symbolic_3-rank4_lora` | `rank4_lora` | 2.0 |

## Duplicate/Retry Rows

- `phase3a_symbolic_1-naive_lora_high_lr-attempt-2`

## Runs Excluded With Reason

- none
