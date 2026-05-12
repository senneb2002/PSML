from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

from plastic_lab.config import load_mapping

TaskSplit = Literal["train", "target_eval", "holdout", "regression", "general"]


@dataclass(frozen=True)
class Task:
    id: str
    split: TaskSplit
    input: Any
    expected: Any
    family: str = "general"
    metadata: dict[str, Any] = field(default_factory=dict)


def load_tasks(path: str | Path) -> list[Task]:
    task_path = Path(path)
    if task_path.is_dir():
        return _load_task_directory(task_path)
    if task_path.suffix == ".jsonl":
        return [
            task_from_mapping(json.loads(line))
            for line in task_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    raw = load_mapping(task_path)
    rows = raw.get("tasks")
    if not isinstance(rows, list):
        raise ValueError(f"Expected a 'tasks' list in {path}")
    return [task_from_mapping(row) for row in rows]


def _load_task_directory(path: Path) -> list[Task]:
    tasks: list[Task] = []
    for split in ("train", "target_eval", "holdout", "regression", "general"):
        split_path = path / f"{split}.jsonl"
        if not split_path.exists():
            continue
        tasks.extend(
            task_from_mapping(json.loads(line))
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if not tasks:
        raise ValueError(f"No task JSONL files found in {path}")
    return tasks


def task_from_mapping(row: dict[str, Any]) -> Task:
    return Task(
        id=str(row["id"]),
        split=_validate_split(str(row["split"])),
        input=row["input"],
        expected=row["expected"],
        family=str(row.get("family", row.get("metadata", {}).get("family", "general"))),
        metadata=dict(row.get("metadata", {})),
    )


def tasks_by_split(tasks: list[Task]) -> dict[TaskSplit, list[Task]]:
    grouped: dict[TaskSplit, list[Task]] = {
        "train": [],
        "target_eval": [],
        "holdout": [],
        "regression": [],
        "general": [],
    }
    for task in tasks:
        grouped[task.split].append(task)
    return grouped


def _validate_split(value: str) -> TaskSplit:
    allowed = {"train", "target_eval", "holdout", "regression", "general"}
    if value not in allowed:
        raise ValueError(f"Unsupported task split: {value}")
    return value  # type: ignore[return-value]
