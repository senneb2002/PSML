# AGENTS.md

## Project

Plastic Small Model Lab / Multi-Scale Plastic Intelligence.

Build a small continual-learning experiment where a frozen base model improves locally through adapters, candidate updates, old-vs-new evaluation, regression replay, and rollback.

## Current milestone

Only implement Phase 1: local plasticity.

Do not implement global learning, promotion, or self-modifying learner logic yet.

## Hard constraints

- The base model must remain frozen.
- Learning must happen through adapters/checkpoints.
- Every proposed update must be evaluated old-vs-new before commit.
- Every update must be rollback-safe.
- Do not rely on prompt memory as the learning mechanism.
- Keep experiments deterministic where possible.
- Every experiment must write machine-readable JSON results.
- Prefer simple, inspectable code over clever abstractions.

## Definition of done

A change is done only when:

1. It has tests.
2. `pytest` passes.
3. The experiment can be run from the command line.
4. Results include:
   - old score
   - new score
   - regression score
   - holdout score
   - accept/reject decision
   - checkpoint path
   - rollback path
5. The README explains how to reproduce it.

## Commands

Use these unless the repo changes:

```bash
pytest -q
python -m plastic_lab.experiments.phase1_local_plasticity --config configs/phase1_toy.yaml