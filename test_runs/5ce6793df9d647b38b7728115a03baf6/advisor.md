# Phase 2D Advisor Calibration

This report evaluates prediction-before-evaluation advisor annotations. The advisor is observational only and does not control Phase 1 decisions.

## Summary

- Outcome rows: 4
- Rows with advisor predictions: 4
- Real experiment advisor rows in primary metrics: 4
- Test/fixture advisor rows separated: 0
- Excluded run ID prefix: `advisor-test`
- Benchmark filter: none
- Real runs only: True
- Rows missing candidate_recipe: 0

## Real Experiment Advisor Metrics

### Prediction Accuracy By Target

| Target | Count | Correct | Accuracy |
|---|---:|---:|---:|
| `will_regress` | 4 | 2 | 0.500 |
| `will_be_accepted` | 4 | 3 | 0.750 |
| `will_be_selected` | 4 | 3 | 0.750 |

### Binary Risk Buckets

| Target | Binary risk bucket | Count | Actual positive rate |
|---|---|---:|---:|
| `will_be_accepted` | `predicted_high_risk` | 4 | 0.750 |
| `will_be_selected` | `predicted_high_risk` | 4 | 0.750 |
| `will_regress` | `predicted_high_risk` | 2 | 0.500 |
| `will_regress` | `predicted_low_risk` | 2 | 0.500 |

### Heuristic Score Buckets

| Target | Heuristic score bucket | Count | Avg score error |
|---|---|---:|---:|
| `will_be_accepted` | `0.7-0.8` | 4 | 0.375 |
| `will_be_selected` | `0.7-0.8` | 4 | 0.375 |
| `will_regress` | `0.1-0.2` | 1 | 0.100 |
| `will_regress` | `0.2-0.3` | 1 | 0.800 |
| `will_regress` | `0.7-0.8` | 1 | 0.300 |
| `will_regress` | `0.8-0.9` | 1 | 0.800 |

Advisor scores are heuristic/prior scores unless the predictor explicitly provides calibrated probabilities.

### False Positives / False Negatives

| Target | False positives | False negatives |
|---|---:|---:|
| `will_regress` | 1 | 1 |
| `will_be_accepted` | 1 | 0 |
| `will_be_selected` | 1 | 0 |

### Predictor Warned But Candidate Passed

- `r1` / `c1` / `replay_lora_low_replay`

### Predictor Missed Regression

- `r2` / `c2` / `naive_lora_high_lr`

### Benchmark-Level Accuracy

| Benchmark | Target | Count | Accuracy |
|---|---|---:|---:|
| `coding_contrastive` | `will_regress` | 1 | 0.000 |
| `coding_contrastive` | `will_be_accepted` | 1 | 1.000 |
| `coding_contrastive` | `will_be_selected` | 1 | 1.000 |
| `tiny_repo_coding` | `will_regress` | 3 | 0.667 |
| `tiny_repo_coding` | `will_be_accepted` | 3 | 0.667 |
| `tiny_repo_coding` | `will_be_selected` | 3 | 0.667 |

### Recipe-Level Accuracy

| Candidate recipe | Target | Count | Accuracy |
|---|---|---:|---:|
| `naive_lora_high_lr` | `will_regress` | 1 | 0.000 |
| `naive_lora_high_lr` | `will_be_accepted` | 1 | 1.000 |
| `naive_lora_high_lr` | `will_be_selected` | 1 | 1.000 |
| `replay_lora_low_replay` | `will_regress` | 3 | 0.667 |
| `replay_lora_low_replay` | `will_be_accepted` | 3 | 0.667 |
| `replay_lora_low_replay` | `will_be_selected` | 3 | 0.667 |

### Candidate-Set And Task-Context Feature Coverage

| Feature | Present rows | Coverage |
|---|---:|---:|
| `target_family_count` | 0 | 0.000 |
| `holdout_family_count` | 0 | 0.000 |
| `regression_family_count` | 0 | 0.000 |
| `target_regression_family_overlap_count` | 0 | 0.000 |
| `target_regression_family_overlap_ratio` | 0 | 0.000 |
| `protected_regression_task_count` | 0 | 0.000 |
| `near_conflict_task_count` | 0 | 0.000 |
| `replay_family_count` | 0 | 0.000 |
| `replay_target_family_coverage_ratio` | 0 | 0.000 |
| `replay_regression_family_coverage_ratio` | 0 | 0.000 |
| `replay_quality_score_v0` | 0 | 0.000 |
| `learning_rate_x_replay_bucket` | 0 | 0.000 |
| `learning_rate_x_rank_bucket` | 0 | 0.000 |
| `replay_bucket_x_rank_bucket` | 0 | 0.000 |
| `candidate_count_in_run` | 0 | 0.000 |
| `candidate_recipe_rank_by_prior_acceptance` | 0 | 0.000 |
| `candidate_recipe_rank_by_prior_regression_risk` | 0 | 0.000 |
| `candidate_recipe_rank_by_replay_count` | 0 | 0.000 |
| `candidate_recipe_rank_by_learning_rate` | 0 | 0.000 |
| `is_highest_prior_acceptance_candidate` | 0 | 0.000 |
| `is_lowest_prior_regression_risk_candidate` | 0 | 0.000 |
| `competing_candidate_recipes` | 0 | 0.000 |

## Test/Fixture Advisor Metrics

### Prediction Accuracy By Target

| Target | Count | Correct | Accuracy |
|---|---:|---:|---:|
| `will_regress` | 0 | 0 | 0.000 |
| `will_be_accepted` | 0 | 0 | 0.000 |
| `will_be_selected` | 0 | 0 | 0.000 |

### Binary Risk Buckets

| Target | Binary risk bucket | Count | Actual positive rate |
|---|---|---:|---:|

### Heuristic Score Buckets

| Target | Heuristic score bucket | Count | Avg score error |
|---|---|---:|---:|

Advisor scores are heuristic/prior scores unless the predictor explicitly provides calibrated probabilities.

### False Positives / False Negatives

| Target | False positives | False negatives |
|---|---:|---:|
| `will_regress` | 0 | 0 |
| `will_be_accepted` | 0 | 0 |
| `will_be_selected` | 0 | 0 |

### Predictor Warned But Candidate Passed

- none

### Predictor Missed Regression

- none

### Benchmark-Level Accuracy

| Benchmark | Target | Count | Accuracy |
|---|---|---:|---:|

### Recipe-Level Accuracy

| Candidate recipe | Target | Count | Accuracy |
|---|---|---:|---:|

### Candidate-Set And Task-Context Feature Coverage

| Feature | Present rows | Coverage |
|---|---:|---:|
| `target_family_count` | 0 | 0.000 |
| `holdout_family_count` | 0 | 0.000 |
| `regression_family_count` | 0 | 0.000 |
| `target_regression_family_overlap_count` | 0 | 0.000 |
| `target_regression_family_overlap_ratio` | 0 | 0.000 |
| `protected_regression_task_count` | 0 | 0.000 |
| `near_conflict_task_count` | 0 | 0.000 |
| `replay_family_count` | 0 | 0.000 |
| `replay_target_family_coverage_ratio` | 0 | 0.000 |
| `replay_regression_family_coverage_ratio` | 0 | 0.000 |
| `replay_quality_score_v0` | 0 | 0.000 |
| `learning_rate_x_replay_bucket` | 0 | 0.000 |
| `learning_rate_x_rank_bucket` | 0 | 0.000 |
| `replay_bucket_x_rank_bucket` | 0 | 0.000 |
| `candidate_count_in_run` | 0 | 0.000 |
| `candidate_recipe_rank_by_prior_acceptance` | 0 | 0.000 |
| `candidate_recipe_rank_by_prior_regression_risk` | 0 | 0.000 |
| `candidate_recipe_rank_by_replay_count` | 0 | 0.000 |
| `candidate_recipe_rank_by_learning_rate` | 0 | 0.000 |
| `is_highest_prior_acceptance_candidate` | 0 | 0.000 |
| `is_lowest_prior_regression_risk_candidate` | 0 | 0.000 |
| `competing_candidate_recipes` | 0 | 0.000 |

## Metadata Quality

- Rows with missing metadata: 4
- Missing candidate_recipe count: 0
- Warning: Phase 2F feature `target_family_count` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `holdout_family_count` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `regression_family_count` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `target_regression_family_overlap_count` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `target_regression_family_overlap_ratio` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `protected_regression_task_count` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `near_conflict_task_count` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `replay_family_count` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `replay_target_family_coverage_ratio` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `replay_regression_family_coverage_ratio` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `replay_quality_score_v0` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `learning_rate_x_replay_bucket` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `learning_rate_x_rank_bucket` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `replay_bucket_x_rank_bucket` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `candidate_count_in_run` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `candidate_recipe_rank_by_prior_acceptance` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `candidate_recipe_rank_by_prior_regression_risk` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `candidate_recipe_rank_by_replay_count` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `candidate_recipe_rank_by_learning_rate` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `is_highest_prior_acceptance_candidate` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `is_lowest_prior_regression_risk_candidate` coverage is below 90% (0/4, 0.000)
- Warning: Phase 2F feature `competing_candidate_recipes` coverage is below 90% (0/4, 0.000)

| Run ID | Candidate ID | Missing fields |
|---|---|---|
| `r1` | `c1` | `seed, learning_rate, learning_rate_bucket, replay_examples_used, replay_count_bucket, lora_rank, lora_rank_bucket, train_examples_used, optimizer_steps` |
| `r2` | `c2` | `seed, learning_rate, learning_rate_bucket, replay_examples_used, replay_count_bucket, lora_rank, lora_rank_bucket, train_examples_used, optimizer_steps` |
| `r3` | `c3` | `seed, learning_rate, learning_rate_bucket, replay_examples_used, replay_count_bucket, lora_rank, lora_rank_bucket, train_examples_used, optimizer_steps` |
| `r4` | `c4` | `seed, learning_rate, learning_rate_bucket, replay_examples_used, replay_count_bucket, lora_rank, lora_rank_bucket, train_examples_used, optimizer_steps` |
