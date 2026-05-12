# Phase 2C Offline Predictor Report

This report trains and evaluates an offline predictor over Phase 1 candidate outcomes. It does not control Phase 1 decisions.

## Dataset

- Candidate outcomes: 384
- Target: `will_regress`
- Predictor: `standard_library_prior_predictor`
- Split group: `run_id`
- Train rows: 344
- Test rows: 40

## Predictor Metrics

| Model | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| offline predictor | 0.975 | 1.000 | 0.923 | 0.960 | 12 | 27 | 0 | 1 |

## Baseline Comparison

| Model | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always choose replay_lora | 0.025 | 0.036 | 0.077 | 0.049 | 1 | 0 | 27 | 12 |
| prior acceptance rate by candidate type | 0.975 | 1.000 | 0.923 | 0.960 | 12 | 27 | 0 | 1 |
| prior acceptance rate by candidate recipe | 0.975 | 1.000 | 0.923 | 0.960 | 12 | 27 | 0 | 1 |
| most replay examples | 0.525 | 0.000 | 0.000 | 0.000 | 0 | 21 | 6 | 13 |

## Data-Quality Warnings

- benchmark leakage likely: one benchmark exceeds 50% of candidate rows
