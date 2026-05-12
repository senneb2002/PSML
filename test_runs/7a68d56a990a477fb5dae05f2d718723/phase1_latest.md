# Phase 1 Local Plasticity Report: phase1_reject

## Results

| Metric | Value |
|---|---:|
| Old target score | 0.000 |
| New target score | 1.000 |
| Holdout score | 1.000 |
| Regression score | 0.000 |
| Target delta | 1.000 |
| Holdout delta | 1.000 |
| Regression delta | -1.000 |
| Decision | reject |

## Interpretation

The candidate improved target behavior by 1.000.
The candidate generalized to holdout tasks with a holdout delta of 1.000.
The candidate damaged regression behavior by 1.000.
The candidate was rejected because regression_drop_exceeded.

## Checkpoint Behavior

- Candidate checkpoint path: `checkpoints/phase1_reject/phase1_reject-candidate-1`
- Previous active checkpoint: `base`
- Final active checkpoint: `base`
- Rollback occurred: `True`
- Rollback path: `checkpoints/phase1_reject/base/adapter.json`

## Conclusion

The Phase 1 protocol worked: the candidate was evaluated old-vs-new, decided by thresholds, and checkpoint state was updated rollback-safely.
