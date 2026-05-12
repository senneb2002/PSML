# Phase 2C Offline Predictor Report

This report trains and evaluates an offline predictor over Phase 1 candidate outcomes. It does not control Phase 1 decisions.

## Dataset

- Candidate outcomes: 384
- Target: `will_be_accepted`
- Predictor: `standard_library_prior_predictor`
- Split group: `run_id`
- Train rows: 344
- Test rows: 40

## Predictor Metrics

| Model | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| offline predictor | 0.975 | 0.964 | 1.000 | 0.982 | 27 | 12 | 1 | 0 |

## Baseline Comparison

| Model | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always choose replay_lora | 0.975 | 0.964 | 1.000 | 0.982 | 27 | 12 | 1 | 0 |
| prior acceptance rate by candidate type | 0.975 | 0.964 | 1.000 | 0.982 | 27 | 12 | 1 | 0 |
| prior acceptance rate by candidate recipe | 0.975 | 0.964 | 1.000 | 0.982 | 27 | 12 | 1 | 0 |
| most replay examples | 0.475 | 1.000 | 0.222 | 0.364 | 6 | 13 | 0 | 21 |

## Data-Quality Warnings

- benchmark leakage likely: one benchmark exceeds 50% of candidate rows
