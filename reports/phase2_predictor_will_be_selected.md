# Phase 2C Offline Predictor Report

This report trains and evaluates an offline predictor over Phase 1 candidate outcomes. It does not control Phase 1 decisions.

## Dataset

- Candidate outcomes: 384
- Target: `will_be_selected`
- Predictor: `standard_library_prior_predictor`
- Split group: `run_id`
- Train rows: 344
- Test rows: 40

## Predictor Metrics

| Model | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| offline predictor | 1.000 | 1.000 | 1.000 | 1.000 | 6 | 34 | 0 | 0 |

## Baseline Comparison

| Model | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always choose replay_lora | 0.450 | 0.214 | 1.000 | 0.353 | 6 | 12 | 22 | 0 |
| prior acceptance rate by candidate type | 0.450 | 0.214 | 1.000 | 0.353 | 6 | 12 | 22 | 0 |
| prior acceptance rate by candidate recipe | 1.000 | 1.000 | 1.000 | 1.000 | 6 | 34 | 0 | 0 |
| most replay examples | 0.700 | 0.000 | 0.000 | 0.000 | 0 | 28 | 6 | 6 |

## Data-Quality Warnings

- benchmark leakage likely: one benchmark exceeds 50% of candidate rows
