# Phase 2E Advisor Disagreements

This report inspects where the Phase 2 advisor disagreed with observed Phase 1 outcomes. The advisor remains observational only; Phase 1 gates still decide acceptance, selection, and rollback.

## Summary

- Outcome rows: 2
- Rows with advisor predictions: 2
- Rows in primary analysis: 2
- Test/fixture rows separated: 0
- Disagreements in primary analysis: 4
- Fixture disagreements separated: 0
- Excluded run ID prefix: `advisor-test`
- Benchmark filter: none
- Real runs only: False

## Disagreement Counts

| Target | False positives | False negatives |
|---|---:|---:|
| `will_regress` | 1 | 1 |
| `will_be_accepted` | 1 | 0 |
| `will_be_selected` | 0 | 1 |

## False Positives And False Negatives By Target

### `will_regress`

#### False Positives

| Run | Candidate | Recipe | Benchmark | Families | Candidate set | Prior accept rank | Prior risk rank | Target delta | Holdout delta | Regression delta | Predicted | Score | Actual | Explanation | Recommendations |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| `real-safe-naive` | `real-safe-naive-naive_lora_low_lr` | `naive_lora_low_lr` | `symbolic_contrastive` | uppercase, reverse | n/a | n/a | n/a | 0.250 | 0.200 | 0.000 | True | 0.720 | False | The advisor treated naive LoRA as risky, but the low learning rate made the update conservative. | Add task-family conflict overlap features between target, holdout, and regression splits.; Add per-family replay coverage and protected-regression counts.; Track target-only conservatism features such as low learning rate and small step count. |

#### False Negatives

| Run | Candidate | Recipe | Benchmark | Families | Candidate set | Prior accept rank | Prior risk rank | Target delta | Holdout delta | Regression delta | Predicted | Score | Actual | Explanation | Recommendations |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| `real-unsafe-replay` | `real-unsafe-replay-replay_lora_high_lr` | `replay_lora_high_lr` | `tiny_repo_coding` | normalize_strings, unchanged_similar_functions | n/a | n/a | n/a | 0.300 | 0.100 | -0.200 | False | 0.250 | True | High learning rate can override replay protection; the advisor likely missed a learning-rate by replay interaction. | Add task-family conflict overlap features between target, holdout, and regression splits.; Add per-family replay coverage and protected-regression counts.; Add learning-rate by replay-count and learning-rate by rank interaction features.; Track replay quality, not only replay quantity.; Add near-conflict stress tags for cases the advisor currently misses. |

### `will_be_accepted`

#### False Positives

| Run | Candidate | Recipe | Benchmark | Families | Candidate set | Prior accept rank | Prior risk rank | Target delta | Holdout delta | Regression delta | Predicted | Score | Actual | Explanation | Recommendations |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| `real-unsafe-replay` | `real-unsafe-replay-replay_lora_high_lr` | `replay_lora_high_lr` | `tiny_repo_coding` | normalize_strings, unchanged_similar_functions | n/a | n/a | n/a | 0.300 | 0.100 | -0.200 | True | 0.780 | False | The advisor was too optimistic and likely missed a gate-specific failure such as weak holdout, regression damage, or another candidate winning selection. | Add task-family conflict overlap features between target, holdout, and regression splits.; Add per-family replay coverage and protected-regression counts.; Add learning-rate by replay-count and learning-rate by rank interaction features.; Track replay quality, not only replay quantity. |

#### False Negatives

- none

### `will_be_selected`

#### False Positives

- none

#### False Negatives

| Run | Candidate | Recipe | Benchmark | Families | Candidate set | Prior accept rank | Prior risk rank | Target delta | Holdout delta | Regression delta | Predicted | Score | Actual | Explanation | Recommendations |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| `real-safe-naive` | `real-safe-naive-naive_lora_low_lr` | `naive_lora_low_lr` | `symbolic_contrastive` | uppercase, reverse | n/a | n/a | n/a | 0.250 | 0.200 | 0.000 | False | 0.400 | True | The advisor was too pessimistic about the recipe and did not capture this run's favorable target, holdout, and regression balance. | Add task-family conflict overlap features between target, holdout, and regression splits.; Add per-family replay coverage and protected-regression counts.; Track target-only conservatism features such as low learning rate and small step count.; Add candidate-set context features so the advisor can distinguish eligible from selected.; Add near-conflict stress tags for cases the advisor currently misses. |


## Feature Addition Recommendations

- Add task-family conflict overlap features between target, holdout, and regression splits. (4 cases)
- Add per-family replay coverage and protected-regression counts. (4 cases)
- Track target-only conservatism features such as low learning rate and small step count. (2 cases)
- Add near-conflict stress tags for cases the advisor currently misses. (2 cases)
- Add learning-rate by replay-count and learning-rate by rank interaction features. (2 cases)
- Track replay quality, not only replay quantity. (2 cases)
- Add candidate-set context features so the advisor can distinguish eligible from selected. (1 cases)

## Test/Fixture Disagreements

- none
