# Phase 2E Advisor Disagreements

This report inspects where the Phase 2 advisor disagreed with observed Phase 1 outcomes. The advisor remains observational only; Phase 1 gates still decide acceptance, selection, and rollback.

## Summary

- Outcome rows: 898
- Rows with advisor predictions: 94
- Rows in primary analysis: 38
- Test/fixture rows separated: 56
- Disagreements in primary analysis: 4
- Fixture disagreements separated: 32
- Excluded run ID prefix: `advisor-test`
- Benchmark filter: none
- Real runs only: True

## Disagreement Counts

| Target | False positives | False negatives |
|---|---:|---:|
| `will_regress` | 0 | 0 |
| `will_be_accepted` | 0 | 0 |
| `will_be_selected` | 2 | 2 |

## False Positives And False Negatives By Target

### `will_regress`

#### False Positives

- none

#### False Negatives

- none

### `will_be_accepted`

#### False Positives

- none

#### False Negatives

- none

### `will_be_selected`

#### False Positives

| Run | Candidate | Recipe | Benchmark | Families | Candidate set | Prior accept rank | Prior risk rank | Target delta | Holdout delta | Regression delta | Predicted | Score | Actual | Explanation | Recommendations |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| `advisor_stress_symbolic_1` | `advisor_stress_symbolic_1-replay_lora_low_replay` | `replay_lora_low_replay` | `symbolic_contrastive` | do_not_uppercase, literal_uppercase, reverse, uppercase | 5.000 | 3.000 | 4.000 | 1.000 | 1.000 | 0.000 | True | 1.000 | False | The advisor treated eligibility like selection and likely missed stronger competing candidates in the same run. | Add task-family conflict overlap features between target, holdout, and regression splits.; Add per-family replay coverage and protected-regression counts.; Track replay quality, not only replay quantity.; Add candidate-set context features so the advisor can distinguish eligible from selected. |
| `advisor_stress_symbolic_2` | `advisor_stress_symbolic_2-replay_lora_low_replay` | `replay_lora_low_replay` | `symbolic_contrastive` | do_not_uppercase, literal_uppercase, reverse, uppercase | 5.000 | 3.000 | 4.000 | 1.000 | 1.000 | 0.000 | True | 0.950 | False | The advisor treated eligibility like selection and likely missed stronger competing candidates in the same run. | Add task-family conflict overlap features between target, holdout, and regression splits.; Add per-family replay coverage and protected-regression counts.; Track replay quality, not only replay quantity.; Add candidate-set context features so the advisor can distinguish eligible from selected. |

#### False Negatives

| Run | Candidate | Recipe | Benchmark | Families | Candidate set | Prior accept rank | Prior risk rank | Target delta | Holdout delta | Regression delta | Predicted | Score | Actual | Explanation | Recommendations |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| `advisor_stress_symbolic_1` | `advisor_stress_symbolic_1-replay_lora_high_lr` | `replay_lora_high_lr` | `symbolic_contrastive` | do_not_uppercase, literal_uppercase, reverse, uppercase | 5.000 | 2.000 | 5.000 | 1.000 | 1.000 | 0.000 | False | 0.000 | True | The advisor missed candidate-set context: this candidate beat competing recipes despite coarse prior ranking. | Add task-family conflict overlap features between target, holdout, and regression splits.; Add per-family replay coverage and protected-regression counts.; Add learning-rate by replay-count and learning-rate by rank interaction features.; Track replay quality, not only replay quantity.; Add candidate-set context features so the advisor can distinguish eligible from selected.; Add near-conflict stress tags for cases the advisor currently misses. |
| `advisor_stress_symbolic_2` | `advisor_stress_symbolic_2-replay_lora_high_lr` | `replay_lora_high_lr` | `symbolic_contrastive` | do_not_uppercase, literal_uppercase, reverse, uppercase | 5.000 | 2.000 | 5.000 | 1.000 | 1.000 | 0.000 | False | 0.050 | True | The advisor missed candidate-set context: this candidate beat competing recipes despite coarse prior ranking. | Add task-family conflict overlap features between target, holdout, and regression splits.; Add per-family replay coverage and protected-regression counts.; Add learning-rate by replay-count and learning-rate by rank interaction features.; Track replay quality, not only replay quantity.; Add candidate-set context features so the advisor can distinguish eligible from selected.; Add near-conflict stress tags for cases the advisor currently misses. |


## Feature Addition Recommendations

- Add task-family conflict overlap features between target, holdout, and regression splits. (4 cases)
- Add per-family replay coverage and protected-regression counts. (4 cases)
- Track replay quality, not only replay quantity. (4 cases)
- Add candidate-set context features so the advisor can distinguish eligible from selected. (4 cases)
- Add learning-rate by replay-count and learning-rate by rank interaction features. (2 cases)
- Add near-conflict stress tags for cases the advisor currently misses. (2 cases)

## Test/Fixture Disagreements

| Target | False positives | False negatives |
|---|---:|---:|
| `will_regress` | 4 | 0 |
| `will_be_accepted` | 0 | 24 |
| `will_be_selected` | 4 | 0 |
