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
| Run mode | unknown |

## Family Results

| Family | Count | Old score | New score | Delta | Improvements | Regression failures |
|---|---:|---:|---:|---:|---:|---:|
| `unknown` | 4 | 0.750 | 0.500 | -0.250 | 1 | 2 |

## Family/Split Results

| Family | Split | Count | Old score | New score | Delta | Improvements | Regression failures |
|---|---|---:|---:|---:|---:|---:|---:|
| `unknown` | general | 1 | 1.000 | 1.000 | 0.000 | 0 | 0 |
| `unknown` | regression | 2 | 1.000 | 0.000 | -1.000 | 0 | 2 |
| `unknown` | target_eval | 1 | 0.000 | 1.000 | 1.000 | 1 | 0 |

## Candidate Search

| Candidate | Training selection | Train examples | Replay examples | Optimizer steps | Train runtime | Train loss | Trainable params | Adapter size | Target delta | Holdout delta | Regression delta | Eligible | Weighted score | Selection rank | Selected | Decision | Reject reason | Selection reason | Active checkpoint after decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `unknown` | target_only | 0 | 0 | unknown | unknown | unknown | unknown | unknown | 1.000 | 1.000 | -1.000 | False | unknown | unknown | False | reject | regression_drop_exceeded |  | `unknown` |

## Timing Summary

- Total runtime: `unknown` seconds
- Slowest candidate: `None`
- Total adapter checkpoint size: `0` bytes

| Candidate | Training time | Eval time |
|---|---:|---:|

## Interpretation

The candidate improved target behavior by 1.000.
The candidate generalized to holdout tasks with a holdout delta of 1.000.
The candidate damaged regression behavior by 1.000.
The candidate was rejected because regression_drop_exceeded.
Short reject reason: regression split failed on regression-identity-0, regression-identity-4.

## Candidate Diagnostics

### `unknown`

Role: selected candidate diagnostics.
Reject split diagnosis: regression split failed on regression-identity-0, regression-identity-4.

#### Improved Target Tasks

- `target-increment-2` (target_eval): old=`2`, new=`3`, expected=`3`, delta=1.000

#### Improved Holdout Tasks

No improved holdout tasks were recorded.

#### Broken Regression Tasks

- `regression-identity-0` (regression): old=`0`, new=`1`, expected=`0`, delta=-1.000
- `regression-identity-4` (regression): old=`4`, new=`5`, expected=`4`, delta=-1.000

#### Unchanged Tasks

- `general-unchanged` (general): old=`9`, new=`9`, expected=`9`, delta=0.000


## Checkpoint Behavior

- Run mode: `unknown`
- Active policy: `unknown`
- Starting checkpoint: `unknown`
- Starting checkpoint path: `unknown`
- Candidate checkpoint path: `checkpoints/phase1_reject/phase1_reject-candidate-1`
- Previous active checkpoint: `base`
- Final active checkpoint: `base`
- Rollback occurred: `True`
- Rollback path: `checkpoints/phase1_reject/base/adapter.json`

## Conclusion

The Phase 1 protocol worked: the candidate was evaluated old-vs-new, decided by thresholds, and checkpoint state was updated rollback-safely.
