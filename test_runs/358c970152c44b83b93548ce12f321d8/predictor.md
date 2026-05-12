# Phase 2C Offline Predictor Report

This report trains and evaluates an offline predictor over Phase 1 candidate outcomes. It does not control Phase 1 decisions.

## Dataset

- Candidate outcomes: 12
- Target: `will_be_selected`
- Predictor: `standard_library_prior_predictor`
- Split group: `run_id`
- Train rows: 8
- Test rows: 4

## Predictor Metrics

| Model | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| offline predictor | 1.000 | 1.000 | 1.000 | 1.000 | 2 | 2 | 0 | 0 |

## Baseline Comparison

| Model | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always choose replay_lora | 1.000 | 1.000 | 1.000 | 1.000 | 2 | 2 | 0 | 0 |
| prior acceptance rate by candidate type | 1.000 | 1.000 | 1.000 | 1.000 | 2 | 2 | 0 | 0 |
| prior acceptance rate by candidate recipe | 1.000 | 1.000 | 1.000 | 1.000 | 2 | 2 | 0 | 0 |
| most replay examples | 1.000 | 1.000 | 1.000 | 1.000 | 2 | 2 | 0 | 0 |

## Data-Quality Warnings

- too few examples: fewer than 50 candidate outcomes
