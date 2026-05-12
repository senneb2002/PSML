from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from plastic_lab.phase2.dataset import Outcome, load_outcomes
from plastic_lab.phase2.features import (
    add_context_and_candidate_set_features,
    interaction_features,
    task_context_features,
)
from plastic_lab.tasks import Task, load_tasks, tasks_by_split


BENCHMARK_TASK_PATHS = {
    "symbolic_contrastive": Path("data/benchmarks/symbolic_contrastive"),
    "coding_contrastive": Path("data/benchmarks/coding_contrastive"),
    "tiny_repo_coding": Path("data/benchmarks/tiny_repo_coding"),
    "symbolic_small": Path("data/benchmarks/symbolic_small"),
}


def backfill_rows(rows: list[Outcome]) -> list[Outcome]:
    benchmark_cache: dict[str, dict[str, list[Task]]] = {}
    enriched = []
    for row in rows:
        next_row = dict(row)
        benchmark = str(next_row.get("benchmark_name", "") or "")
        grouped = _benchmark_grouped_tasks(benchmark, benchmark_cache)
        if grouped is not None:
            next_row.update(_task_context_from_benchmark(next_row, grouped))
        next_row.update(interaction_features(next_row))
        enriched.append(next_row)
    return add_context_and_candidate_set_features(enriched)


def write_jsonl(rows: list[Outcome], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _benchmark_grouped_tasks(
    benchmark: str,
    cache: dict[str, dict[str, list[Task]]],
) -> dict[str, list[Task]] | None:
    if benchmark in cache:
        return cache[benchmark]
    path = BENCHMARK_TASK_PATHS.get(benchmark)
    if path is None or not path.exists():
        return None
    grouped = tasks_by_split(load_tasks(path))
    cache[benchmark] = grouped
    return grouped


def _task_context_from_benchmark(row: Outcome, grouped: dict[str, list[Task]]) -> dict[str, Any]:
    eval_rows = [
        _task_to_row(task)
        for split in ("target_eval", "holdout", "regression")
        for task in grouped.get(split, [])
    ]
    replay_examples = _replay_examples_for_row(row, grouped)
    return task_context_features(eval_rows, replay_examples)


def _replay_examples_for_row(row: Outcome, grouped: dict[str, list[Task]]) -> list[dict[str, Any]]:
    replay_count = _int(row.get("replay_examples_used"))
    if replay_count <= 0:
        return []
    regression_tasks = grouped.get("regression", [])
    return [_task_to_row(task) for task in regression_tasks[:replay_count]]


def _task_to_row(task: Task) -> dict[str, Any]:
    return {
        "task_id": task.id,
        "family": task.family,
        "split": task.split,
        "input": task.input,
        "expected": task.expected,
        "metadata": task.metadata,
    }


def _int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Phase 2F context features into Phase 1 outcome JSONL.")
    parser.add_argument("--outcomes", required=True, help="Input Phase 1 candidate outcome JSONL.")
    parser.add_argument("--out", required=True, help="Output enriched JSONL path.")
    args = parser.parse_args()

    out_path = write_jsonl(backfill_rows(load_outcomes(args.outcomes)), args.out)
    print(f"phase2 feature backfill wrote {out_path}")


if __name__ == "__main__":
    main()
