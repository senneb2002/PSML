# Phase 2D Advisor Calibration

This report evaluates prediction-before-evaluation advisor annotations. The advisor is observational only and does not control Phase 1 decisions.

## Summary

- Outcome rows: 604
- Rows with advisor predictions: 40
- Real experiment advisor rows in primary metrics: 16
- Test/fixture advisor rows separated: 24
- Excluded run ID prefix: `advisor-test`
- Benchmark filter: none
- Real runs only: True
- Rows missing candidate_recipe: 0

## Real Experiment Advisor Metrics

### Prediction Accuracy By Target

| Target | Count | Correct | Accuracy |
|---|---:|---:|---:|
| `will_regress` | 16 | 16 | 1.000 |
| `will_be_accepted` | 16 | 16 | 1.000 |
| `will_be_selected` | 16 | 16 | 1.000 |

### Binary Risk Buckets

| Target | Binary risk bucket | Count | Actual positive rate |
|---|---|---:|---:|
| `will_be_accepted` | `predicted_high_risk` | 8 | 1.000 |
| `will_be_accepted` | `predicted_low_risk` | 8 | 0.000 |
| `will_be_selected` | `predicted_high_risk` | 4 | 1.000 |
| `will_be_selected` | `predicted_low_risk` | 12 | 0.000 |
| `will_regress` | `predicted_high_risk` | 8 | 1.000 |
| `will_regress` | `predicted_low_risk` | 8 | 0.000 |

### Heuristic Score Buckets

| Target | Heuristic score bucket | Count | Avg score error |
|---|---|---:|---:|
| `will_be_accepted` | `0.0-0.1` | 8 | 0.000 |
| `will_be_accepted` | `0.9-1.0` | 8 | 0.037 |
| `will_be_selected` | `0.0-0.1` | 12 | 0.000 |
| `will_be_selected` | `0.9-1.0` | 4 | 0.000 |
| `will_regress` | `0.0-0.1` | 8 | 0.037 |
| `will_regress` | `0.9-1.0` | 8 | 0.000 |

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
| `coding_contrastive` | `will_regress` | 4 | 1.000 |
| `coding_contrastive` | `will_be_accepted` | 4 | 1.000 |
| `coding_contrastive` | `will_be_selected` | 4 | 1.000 |
| `symbolic_contrastive` | `will_regress` | 8 | 1.000 |
| `symbolic_contrastive` | `will_be_accepted` | 8 | 1.000 |
| `symbolic_contrastive` | `will_be_selected` | 8 | 1.000 |
| `tiny_repo_coding` | `will_regress` | 4 | 1.000 |
| `tiny_repo_coding` | `will_be_accepted` | 4 | 1.000 |
| `tiny_repo_coding` | `will_be_selected` | 4 | 1.000 |

### Recipe-Level Accuracy

| Candidate recipe | Target | Count | Accuracy |
|---|---|---:|---:|
| `naive_lora_high_lr` | `will_regress` | 4 | 1.000 |
| `naive_lora_high_lr` | `will_be_accepted` | 4 | 1.000 |
| `naive_lora_high_lr` | `will_be_selected` | 4 | 1.000 |
| `naive_lora_low_lr` | `will_regress` | 4 | 1.000 |
| `naive_lora_low_lr` | `will_be_accepted` | 4 | 1.000 |
| `naive_lora_low_lr` | `will_be_selected` | 4 | 1.000 |
| `replay_lora_high_lr` | `will_regress` | 4 | 1.000 |
| `replay_lora_high_lr` | `will_be_accepted` | 4 | 1.000 |
| `replay_lora_high_lr` | `will_be_selected` | 4 | 1.000 |
| `replay_lora_low_replay` | `will_regress` | 4 | 1.000 |
| `replay_lora_low_replay` | `will_be_accepted` | 4 | 1.000 |
| `replay_lora_low_replay` | `will_be_selected` | 4 | 1.000 |

## Test/Fixture Advisor Metrics

### Prediction Accuracy By Target

| Target | Count | Correct | Accuracy |
|---|---:|---:|---:|
| `will_regress` | 24 | 20 | 0.833 |
| `will_be_accepted` | 24 | 16 | 0.667 |
| `will_be_selected` | 24 | 20 | 0.833 |

### Binary Risk Buckets

| Target | Binary risk bucket | Count | Actual positive rate |
|---|---|---:|---:|
| `will_be_accepted` | `predicted_high_risk` | 16 | 1.000 |
| `will_be_accepted` | `predicted_low_risk` | 8 | 1.000 |
| `will_be_selected` | `predicted_high_risk` | 16 | 0.750 |
| `will_be_selected` | `predicted_low_risk` | 8 | 0.000 |
| `will_regress` | `predicted_high_risk` | 16 | 0.750 |
| `will_regress` | `predicted_low_risk` | 8 | 0.000 |

### Heuristic Score Buckets

| Target | Heuristic score bucket | Count | Avg score error |
|---|---|---:|---:|
| `will_be_accepted` | `0.0-0.1` | 8 | 1.000 |
| `will_be_accepted` | `0.5-0.6` | 8 | 0.500 |
| `will_be_accepted` | `0.9-1.0` | 8 | 0.000 |
| `will_be_selected` | `0.0-0.1` | 8 | 0.000 |
| `will_be_selected` | `0.5-0.6` | 8 | 0.500 |
| `will_be_selected` | `0.9-1.0` | 8 | 0.000 |
| `will_regress` | `0.0-0.1` | 8 | 0.000 |
| `will_regress` | `0.5-0.6` | 8 | 0.500 |
| `will_regress` | `0.9-1.0` | 8 | 0.000 |

Advisor scores are heuristic/prior scores unless the predictor explicitly provides calibrated probabilities.

### False Positives / False Negatives

| Target | False positives | False negatives |
|---|---:|---:|
| `will_regress` | 4 | 0 |
| `will_be_accepted` | 0 | 8 |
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
| `toy_tasks` | `will_regress` | 24 | 0.833 |
| `toy_tasks` | `will_be_accepted` | 24 | 0.667 |
| `toy_tasks` | `will_be_selected` | 24 | 0.833 |

### Recipe-Level Accuracy

| Candidate recipe | Target | Count | Accuracy |
|---|---|---:|---:|
| `naive_lora` | `will_regress` | 12 | 1.000 |
| `naive_lora` | `will_be_accepted` | 12 | 0.333 |
| `naive_lora` | `will_be_selected` | 12 | 0.667 |
| `replay_lora` | `will_regress` | 12 | 0.667 |
| `replay_lora` | `will_be_accepted` | 12 | 1.000 |
| `replay_lora` | `will_be_selected` | 12 | 1.000 |

## Metadata Quality

- Rows with missing metadata: 0
- Missing candidate_recipe count: 0

No rows are missing required advisor metadata.
