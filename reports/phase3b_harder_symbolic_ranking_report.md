# Phase 3B Harder Symbolic Ranking Report

Phase 3B makes candidate ranking harder while keeping the advisor observational. Phase 1 old-vs-new gates still decide acceptance, rejection, rollback, and selection.

## Summary

- Runs: 1
- Candidate rows: 6
- Advisor top-1 accuracy: 0.000
- Advisor top-3 contains winner: 1.000
- `will_regress` accuracy: 0.667
- `will_be_accepted` accuracy: 0.667
- `will_be_selected` accuracy: 0.500

## Candidate Recipe Summary

| Recipe | Count | Eligible | Selected | Regression failures | Avg advisor rank |
|---|---:|---:|---:|---:|---:|
| `naive_lora_medium_lr` | 1 | 0 | 0 | 4 | 6.000 |
| `rank4_lora` | 1 | 1 | 1 | 0 | 3.000 |
| `replay_lora_high_lr` | 1 | 0 | 0 | 2 | 5.000 |
| `replay_lora_high_replay` | 1 | 1 | 0 | 0 | 4.000 |
| `replay_lora_low_replay` | 1 | 0 | 0 | 2 | 1.000 |
| `replay_lora_medium_replay` | 1 | 1 | 0 | 0 | 2.000 |

## Selected Candidate Per Run

| Run ID | Selected candidate | Recipe | Advisor rank |
|---|---|---|---:|
| `phase3b_harder_symbolic_1` | `phase3b_harder_symbolic_1-rank4_lora` | `rank4_lora` | 3.0 |

## Target/Holdout/Regression Deltas By Recipe

| Recipe | Target delta | Holdout delta | Regression delta |
|---|---:|---:|---:|
| `naive_lora_medium_lr` | 0.667 | 0.667 | -0.400 |
| `rank4_lora` | 1.000 | 1.000 | 0.000 |
| `replay_lora_high_lr` | 1.000 | 1.000 | -0.200 |
| `replay_lora_high_replay` | 0.333 | 0.333 | 0.000 |
| `replay_lora_low_replay` | 0.667 | 0.667 | -0.200 |
| `replay_lora_medium_replay` | 0.667 | 0.667 | 0.000 |

## Cost/Time By Recipe

| Recipe | Avg training time | Avg eval time |
|---|---:|---:|
| `naive_lora_medium_lr` | 283.746 | 0.000 |
| `rank4_lora` | 445.695 | 0.000 |
| `replay_lora_high_lr` | 376.284 | 0.000 |
| `replay_lora_high_replay` | 287.727 | 0.000 |
| `replay_lora_low_replay` | 293.724 | 0.000 |
| `replay_lora_medium_replay` | 292.471 | 0.000 |

## Timing Summary

- Wall-clock runtime: `not recorded`
- Total training time: `1979.646` seconds
- Total eval time: `0.002` seconds
- Total measured candidate time: `1979.649` seconds
- Slowest candidate: `phase3b_harder_symbolic_1-rank4_lora`
- Total adapter checkpoint size: `24499754` bytes

| Candidate | Training time | Eval time |
|---|---:|---:|
| `phase3b_harder_symbolic_1-naive_lora_medium_lr` | 283.746 | 0.000 |
| `phase3b_harder_symbolic_1-rank4_lora` | 445.695 | 0.000 |
| `phase3b_harder_symbolic_1-replay_lora_high_lr` | 376.284 | 0.000 |
| `phase3b_harder_symbolic_1-replay_lora_high_replay` | 287.727 | 0.000 |
| `phase3b_harder_symbolic_1-replay_lora_low_replay` | 293.724 | 0.000 |
| `phase3b_harder_symbolic_1-replay_lora_medium_replay` | 292.471 | 0.000 |

## Advisor Rank Vs Actual Rank

| Run ID | Candidate | Recipe | Advisor rank | Actual rank | Eligible | Selected |
|---|---|---|---:|---:|---|---|
| `phase3b_harder_symbolic_1` | `phase3b_harder_symbolic_1-replay_lora_low_replay` | `replay_lora_low_replay` | 1.000 |  | False | False |
| `phase3b_harder_symbolic_1` | `phase3b_harder_symbolic_1-replay_lora_medium_replay` | `replay_lora_medium_replay` | 2.000 | 2.0 | True | False |
| `phase3b_harder_symbolic_1` | `phase3b_harder_symbolic_1-rank4_lora` | `rank4_lora` | 3.000 | 1.0 | True | True |
| `phase3b_harder_symbolic_1` | `phase3b_harder_symbolic_1-replay_lora_high_replay` | `replay_lora_high_replay` | 4.000 | 3.0 | True | False |
| `phase3b_harder_symbolic_1` | `phase3b_harder_symbolic_1-replay_lora_high_lr` | `replay_lora_high_lr` | 5.000 |  | False | False |
| `phase3b_harder_symbolic_1` | `phase3b_harder_symbolic_1-naive_lora_medium_lr` | `naive_lora_medium_lr` | 6.000 |  | False | False |

## Missed Winner Cases

| Run ID | Advisor top | Selected | Selected advisor rank |
|---|---|---|---:|
| `phase3b_harder_symbolic_1` | `phase3b_harder_symbolic_1-replay_lora_low_replay` | `phase3b_harder_symbolic_1-rank4_lora` | 3.000 |

## Why advisor missed the winner

| Run ID | Advisor top recipe | Selected recipe | Top rank | Selected rank | Top replay | Selected replay | Top regression delta | Selected regression delta | Diagnostic labels |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `phase3b_harder_symbolic_1` | `replay_lora_low_replay` | `rank4_lora` | 1.000 | 3.000 | 2.000 | 4.000 | -0.200 | 0.000 | `overtrusted_replay, undervalued_capacity, missed_regression_risk, underweighted_holdout_delta, underweighted_regression_delta` |

## Cases Where All Candidates Tie

- none
