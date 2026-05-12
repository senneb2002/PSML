# Phase 2D Advisor Calibration

This report evaluates prediction-before-evaluation advisor annotations. The advisor is observational only and does not control Phase 1 decisions.

## Summary

- Outcome rows: 898
- Rows with advisor predictions: 94
- Real experiment advisor rows in primary metrics: 38
- Test/fixture advisor rows separated: 56
- Excluded run ID prefix: `advisor-test`
- Benchmark filter: none
- Real runs only: True
- Rows missing candidate_recipe: 0

## Real Experiment Advisor Metrics

### Prediction Accuracy By Target

| Target | Count | Correct | Accuracy |
|---|---:|---:|---:|
| `will_regress` | 38 | 38 | 1.000 |
| `will_be_accepted` | 38 | 38 | 1.000 |
| `will_be_selected` | 38 | 34 | 0.895 |

### Binary Risk Buckets

| Target | Binary risk bucket | Count | Actual positive rate |
|---|---|---:|---:|
| `will_be_accepted` | `predicted_high_risk` | 22 | 1.000 |
| `will_be_accepted` | `predicted_low_risk` | 16 | 0.000 |
| `will_be_selected` | `predicted_high_risk` | 9 | 0.778 |
| `will_be_selected` | `predicted_low_risk` | 29 | 0.069 |
| `will_regress` | `predicted_high_risk` | 16 | 1.000 |
| `will_regress` | `predicted_low_risk` | 22 | 0.000 |

### Heuristic Score Buckets

| Target | Heuristic score bucket | Count | Avg score error |
|---|---|---:|---:|
| `will_be_accepted` | `0.0-0.1` | 16 | 0.000 |
| `will_be_accepted` | `0.9-1.0` | 22 | 0.026 |
| `will_be_selected` | `0.0-0.1` | 29 | 0.067 |
| `will_be_selected` | `0.9-1.0` | 9 | 0.217 |
| `will_regress` | `0.0-0.1` | 22 | 0.026 |
| `will_regress` | `0.9-1.0` | 16 | 0.000 |

Advisor scores are heuristic/prior scores unless the predictor explicitly provides calibrated probabilities.

### False Positives / False Negatives

| Target | False positives | False negatives |
|---|---:|---:|
| `will_regress` | 0 | 0 |
| `will_be_accepted` | 0 | 0 |
| `will_be_selected` | 2 | 2 |

### Predictor Warned But Candidate Passed

- none

### Predictor Missed Regression

- none

### Benchmark-Level Accuracy

| Benchmark | Target | Count | Accuracy |
|---|---|---:|---:|
| `coding_contrastive` | `will_regress` | 4 | 1.000 |
| `coding_contrastive` | `will_be_accepted` | 4 | 1.000 |
| `coding_contrastive` | `will_be_selected` | 4 | 1.000 |
| `symbolic_contrastive` | `will_regress` | 30 | 1.000 |
| `symbolic_contrastive` | `will_be_accepted` | 30 | 1.000 |
| `symbolic_contrastive` | `will_be_selected` | 30 | 0.867 |
| `tiny_repo_coding` | `will_regress` | 4 | 1.000 |
| `tiny_repo_coding` | `will_be_accepted` | 4 | 1.000 |
| `tiny_repo_coding` | `will_be_selected` | 4 | 1.000 |

### Recipe-Level Accuracy

| Candidate recipe | Target | Count | Accuracy |
|---|---|---:|---:|
| `naive_lora_high_lr` | `will_regress` | 7 | 1.000 |
| `naive_lora_high_lr` | `will_be_accepted` | 7 | 1.000 |
| `naive_lora_high_lr` | `will_be_selected` | 7 | 1.000 |
| `naive_lora_low_lr` | `will_regress` | 9 | 1.000 |
| `naive_lora_low_lr` | `will_be_accepted` | 9 | 1.000 |
| `naive_lora_low_lr` | `will_be_selected` | 9 | 1.000 |
| `rank4_lora` | `will_regress` | 2 | 1.000 |
| `rank4_lora` | `will_be_accepted` | 2 | 1.000 |
| `rank4_lora` | `will_be_selected` | 2 | 1.000 |
| `replay_lora_high_lr` | `will_regress` | 9 | 1.000 |
| `replay_lora_high_lr` | `will_be_accepted` | 9 | 1.000 |
| `replay_lora_high_lr` | `will_be_selected` | 9 | 0.778 |
| `replay_lora_high_replay` | `will_regress` | 2 | 1.000 |
| `replay_lora_high_replay` | `will_be_accepted` | 2 | 1.000 |
| `replay_lora_high_replay` | `will_be_selected` | 2 | 1.000 |
| `replay_lora_low_replay` | `will_regress` | 9 | 1.000 |
| `replay_lora_low_replay` | `will_be_accepted` | 9 | 1.000 |
| `replay_lora_low_replay` | `will_be_selected` | 9 | 0.778 |

### Candidate-Set And Task-Context Feature Coverage

| Feature | Present rows | Coverage |
|---|---:|---:|
| `target_family_count` | 38 | 1.000 |
| `holdout_family_count` | 38 | 1.000 |
| `regression_family_count` | 38 | 1.000 |
| `target_regression_family_overlap_count` | 38 | 1.000 |
| `target_regression_family_overlap_ratio` | 38 | 1.000 |
| `protected_regression_task_count` | 38 | 1.000 |
| `near_conflict_task_count` | 38 | 1.000 |
| `replay_family_count` | 38 | 1.000 |
| `replay_target_family_coverage_ratio` | 38 | 1.000 |
| `replay_regression_family_coverage_ratio` | 38 | 1.000 |
| `replay_quality_score_v0` | 38 | 1.000 |
| `learning_rate_x_replay_bucket` | 38 | 1.000 |
| `learning_rate_x_rank_bucket` | 38 | 1.000 |
| `replay_bucket_x_rank_bucket` | 38 | 1.000 |
| `candidate_count_in_run` | 38 | 1.000 |
| `candidate_recipe_rank_by_prior_acceptance` | 38 | 1.000 |
| `candidate_recipe_rank_by_prior_regression_risk` | 38 | 1.000 |
| `candidate_recipe_rank_by_replay_count` | 38 | 1.000 |
| `candidate_recipe_rank_by_learning_rate` | 38 | 1.000 |
| `is_highest_prior_acceptance_candidate` | 38 | 1.000 |
| `is_lowest_prior_regression_risk_candidate` | 38 | 1.000 |
| `competing_candidate_recipes` | 38 | 1.000 |

## Test/Fixture Advisor Metrics

### Prediction Accuracy By Target

| Target | Count | Correct | Accuracy |
|---|---:|---:|---:|
| `will_regress` | 56 | 52 | 0.929 |
| `will_be_accepted` | 56 | 32 | 0.571 |
| `will_be_selected` | 56 | 52 | 0.929 |

### Binary Risk Buckets

| Target | Binary risk bucket | Count | Actual positive rate |
|---|---|---:|---:|
| `will_be_accepted` | `predicted_high_risk` | 32 | 1.000 |
| `will_be_accepted` | `predicted_low_risk` | 24 | 1.000 |
| `will_be_selected` | `predicted_high_risk` | 32 | 0.875 |
| `will_be_selected` | `predicted_low_risk` | 24 | 0.000 |
| `will_regress` | `predicted_high_risk` | 32 | 0.875 |
| `will_regress` | `predicted_low_risk` | 24 | 0.000 |

### Heuristic Score Buckets

| Target | Heuristic score bucket | Count | Avg score error |
|---|---|---:|---:|
| `will_be_accepted` | `0.0-0.1` | 24 | 1.000 |
| `will_be_accepted` | `0.5-0.6` | 8 | 0.500 |
| `will_be_accepted` | `0.9-1.0` | 24 | 0.000 |
| `will_be_selected` | `0.0-0.1` | 24 | 0.000 |
| `will_be_selected` | `0.5-0.6` | 8 | 0.500 |
| `will_be_selected` | `0.9-1.0` | 24 | 0.000 |
| `will_regress` | `0.0-0.1` | 24 | 0.000 |
| `will_regress` | `0.5-0.6` | 8 | 0.500 |
| `will_regress` | `0.9-1.0` | 24 | 0.000 |

Advisor scores are heuristic/prior scores unless the predictor explicitly provides calibrated probabilities.

### False Positives / False Negatives

| Target | False positives | False negatives |
|---|---:|---:|
| `will_regress` | 4 | 0 |
| `will_be_accepted` | 0 | 24 |
| `will_be_selected` | 4 | 0 |

### Predictor Warned But Candidate Passed

- `advisor-test` / `advisor-test-target-only` / `naive_lora`
- `advisor-test` / `advisor-test-target-with-replay` / `replay_lora`
- `advisor-test` / `advisor-test-target-only` / `naive_lora`
- `advisor-test` / `advisor-test-target-with-replay` / `replay_lora`
- `advisor-test` / `advisor-test-target-only` / `naive_lora`
- `advisor-test` / `advisor-test-target-with-replay` / `replay_lora`
- `advisor-test` / `advisor-test-target-only` / `naive_lora`
- `advisor-test` / `advisor-test-target-with-replay` / `replay_lora`
- `advisor-test` / `advisor-test-target-only` / `naive_lora`
- `advisor-test` / `advisor-test-target-only` / `naive_lora`

### Predictor Missed Regression

- none

### Benchmark-Level Accuracy

| Benchmark | Target | Count | Accuracy |
|---|---|---:|---:|
| `toy_tasks` | `will_regress` | 56 | 0.929 |
| `toy_tasks` | `will_be_accepted` | 56 | 0.571 |
| `toy_tasks` | `will_be_selected` | 56 | 0.929 |

### Recipe-Level Accuracy

| Candidate recipe | Target | Count | Accuracy |
|---|---|---:|---:|
| `naive_lora` | `will_regress` | 28 | 1.000 |
| `naive_lora` | `will_be_accepted` | 28 | 0.143 |
| `naive_lora` | `will_be_selected` | 28 | 0.857 |
| `replay_lora` | `will_regress` | 28 | 0.857 |
| `replay_lora` | `will_be_accepted` | 28 | 1.000 |
| `replay_lora` | `will_be_selected` | 28 | 1.000 |

### Candidate-Set And Task-Context Feature Coverage

| Feature | Present rows | Coverage |
|---|---:|---:|
| `target_family_count` | 24 | 0.429 |
| `holdout_family_count` | 24 | 0.429 |
| `regression_family_count` | 24 | 0.429 |
| `target_regression_family_overlap_count` | 24 | 0.429 |
| `target_regression_family_overlap_ratio` | 24 | 0.429 |
| `protected_regression_task_count` | 24 | 0.429 |
| `near_conflict_task_count` | 24 | 0.429 |
| `replay_family_count` | 24 | 0.429 |
| `replay_target_family_coverage_ratio` | 24 | 0.429 |
| `replay_regression_family_coverage_ratio` | 24 | 0.429 |
| `replay_quality_score_v0` | 24 | 0.429 |
| `learning_rate_x_replay_bucket` | 56 | 1.000 |
| `learning_rate_x_rank_bucket` | 56 | 1.000 |
| `replay_bucket_x_rank_bucket` | 56 | 1.000 |
| `candidate_count_in_run` | 56 | 1.000 |
| `candidate_recipe_rank_by_prior_acceptance` | 56 | 1.000 |
| `candidate_recipe_rank_by_prior_regression_risk` | 56 | 1.000 |
| `candidate_recipe_rank_by_replay_count` | 56 | 1.000 |
| `candidate_recipe_rank_by_learning_rate` | 56 | 1.000 |
| `is_highest_prior_acceptance_candidate` | 56 | 1.000 |
| `is_lowest_prior_regression_risk_candidate` | 56 | 1.000 |
| `competing_candidate_recipes` | 56 | 1.000 |

## Metadata Quality

- Rows with missing metadata: 0
- Missing candidate_recipe count: 0

No rows are missing required advisor metadata.
