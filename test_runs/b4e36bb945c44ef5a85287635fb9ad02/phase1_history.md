# Phase 1 Run History

## Runs

| Run ID | Timestamp | Mode | Starting checkpoint | Selected candidate | Decision | Target score/delta | Holdout score/delta | Regression score/delta | Final active checkpoint | Rollback | Reject reason |
|---|---|---|---|---|---|---:|---:|---:|---|---:|---|
| `history-001` | 2026-05-04T10:00:00 | fresh | `base` | `candidate-replay` | accept | 1.000/1.000 | 1.000/1.000 | 1.000/0.000 | `candidate-replay` | False | unknown |
| `history-002` | 2026-05-04T11:00:00 | continual | `candidate-replay` | `unknown` | reject | 0.000/-1.000 | 0.000/-1.000 | 1.000/0.000 | `candidate-replay` | True | target_delta_below_threshold |
| `history-003` | 2026-05-04T12:00:00 | continual | `candidate-replay` | `candidate-replay-2` | accept | 1.000/0.500 | 0.500/0.500 | 1.000/0.000 | `candidate-replay-2` | False | unknown |

## Timeline

### Accepted Updates

- `history-001` accepted `candidate-replay` from `base` -> `candidate-replay`.
- `history-003` accepted `candidate-replay-2` from `candidate-replay` -> `candidate-replay-2`.

### Rejected Updates

- `history-002` rejected `candidate-repeat` because target_delta_below_threshold; active stayed `candidate-replay`.

### Candidate Budget Summary

| Run ID | Candidate | Training selection | Train examples | Replay examples | Optimizer steps | Train runtime | Train loss | Trainable params | Adapter size | Target delta | Holdout delta | Regression delta | Decision | Reject reason | Active checkpoint after decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown | unknown |

### Checkpoint Lineage

- `base` -> `candidate-replay` -> active `candidate-replay`.
- `candidate-replay` -> rejected candidate -> active `candidate-replay`.
- `candidate-replay` -> `candidate-replay-2` -> active `candidate-replay-2`.

### Cumulative Target/Holdout/Regression Trend

| Step | Run ID | Target score | Holdout score | Regression score | Target delta | Holdout delta | Regression delta |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `history-001` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| 2 | `history-002` | 0.000 | 0.000 | 1.000 | -1.000 | -1.000 | 0.000 |
| 3 | `history-003` | 1.000 | 0.500 | 1.000 | 0.500 | 0.500 | 0.000 |
