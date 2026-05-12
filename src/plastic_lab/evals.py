from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import os
import subprocess
import shutil
import sys
import uuid
from typing import Any

from plastic_lab.adapters import FakeAdapter
from plastic_lab.model_interface import Model
from plastic_lab.tasks import Task, TaskSplit


@dataclass(frozen=True)
class EvalResult:
    task_id: str
    family: str
    split: TaskSplit
    input: Any
    old_output: Any
    new_output: Any
    expected_output: Any
    old_score: float
    new_score: float
    delta: float
    changed_behavior: bool
    regression_failure: bool
    improvement: bool
    passed: bool
    notes: str


def evaluate_task(
    model: Model,
    old_adapter: FakeAdapter,
    new_adapter: FakeAdapter,
    task: Task,
    evaluator: str = "normalized_exact",
) -> EvalResult:
    old_output = _predict(model, task, old_adapter)
    new_output = _predict(model, task, new_adapter)
    old_score, old_notes = score_task_output(old_output, task, evaluator)
    new_score, new_notes = score_task_output(new_output, task, evaluator)
    delta = new_score - old_score
    return EvalResult(
        task_id=task.id,
        family=task.family,
        split=task.split,
        input=task.input,
        old_output=old_output,
        new_output=new_output,
        expected_output=task.expected,
        old_score=old_score,
        new_score=new_score,
        delta=delta,
        changed_behavior=old_output != new_output,
        regression_failure=task.split == "regression" and delta < 0,
        improvement=delta > 0,
        passed=new_score >= old_score,
        notes=f"old={old_notes}; new={new_notes}",
    )


def evaluate_old_vs_new(
    model: Model,
    old_adapter: FakeAdapter,
    new_adapter: FakeAdapter,
    tasks: list[Task],
    evaluator: str = "normalized_exact",
) -> list[EvalResult]:
    return [evaluate_task(model, old_adapter, new_adapter, task, evaluator=evaluator) for task in tasks]


def aggregate_scores(results: list[EvalResult]) -> dict[str, dict[str, float | int]]:
    aggregate: dict[str, dict[str, float | int]] = {}
    for split in ("train", "target_eval", "holdout", "regression", "general"):
        split_results = [result for result in results if result.split == split]
        if not split_results:
            aggregate[split] = {"old_score": 0.0, "new_score": 0.0, "delta": 0.0, "count": 0}
            continue
        old_score = sum(result.old_score for result in split_results) / len(split_results)
        new_score = sum(result.new_score for result in split_results) / len(split_results)
        aggregate[split] = {
            "old_score": old_score,
            "new_score": new_score,
            "delta": new_score - old_score,
            "count": len(split_results),
        }
    return aggregate


def score_output(output: Any, expected: Any) -> float:
    if isinstance(output, str) and isinstance(expected, str):
        return 1.0 if normalize_exact_match_text(output) == normalize_exact_match_text(expected) else 0.0
    return 1.0 if output == expected else 0.0


def score_task_output(output: Any, task: Task, evaluator: str = "normalized_exact") -> tuple[float, str]:
    evaluator_name = _normalize_evaluator_name(evaluator)
    if evaluator_name == "pytest":
        return score_with_pytest(str(output), task)
    return score_output(output, task.expected), "normalized_exact_match"


def normalize_exact_match_text(value: str) -> str:
    lines = [line.rstrip() for line in value.strip().splitlines()]
    compact: list[str] = []
    previous_blank = False
    for line in lines:
        is_blank = line == ""
        if is_blank and previous_blank:
            continue
        compact.append(line)
        previous_blank = is_blank
    return "\n".join(compact)


def score_with_pytest(function_source: str, task: Task) -> tuple[float, str]:
    test_code = task.metadata.get("test_code")
    if not test_code:
        return score_output(function_source, task.expected), "pytest_unavailable_no_test_code"
    timeout_seconds = float(task.metadata.get("timeout_seconds", 10.0))
    imports = _metadata_imports(task.metadata.get("imports"))
    tmp_path = _pytest_tmp_root() / f"plastic_lab_pytest_{uuid.uuid4().hex}"
    tmp_path.mkdir(parents=True, exist_ok=False)
    try:
        test_path = tmp_path / "test_candidate.py"
        module_source = "\n".join([*imports, "", function_source.strip(), "", str(test_code).strip(), ""]) + "\n"
        try:
            compile(module_source, "test_candidate.py", "exec")
        except SyntaxError as exc:
            return 0.0, f"pytest_fail syntax_error={exc.msg} line={exc.lineno}"
        test_path.write_text(module_source, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(test_path)],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = _trim_output(exc.stdout)
            stderr = _trim_output(exc.stderr)
            return 0.0, f"pytest_timeout timeout_seconds={timeout_seconds} stdout={stdout} stderr={stderr}"
        stdout = _trim_output(completed.stdout)
        stderr = _trim_output(completed.stderr)
        if completed.returncode == 0:
            return 1.0, f"pytest_pass stdout={stdout} stderr={stderr}"
        return 0.0, f"pytest_fail returncode={completed.returncode} stdout={stdout} stderr={stderr}"
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def pytest_evaluator_stub(function_source: str, task: Task) -> tuple[float, str]:
    return score_with_pytest(function_source, task)


def _normalize_evaluator_name(evaluator: str) -> str:
    if evaluator in {"normalized_exact", "normalized_exact_match", "exact_match"}:
        return "normalized_exact"
    if evaluator == "pytest":
        return "pytest"
    raise ValueError(f"Unsupported evaluator: {evaluator}")


def _metadata_imports(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value]
    raise ValueError("Task metadata.imports must be a string or list of strings")


def _trim_output(value: Any, limit: int = 500) -> str:
    if value is None:
        return ""
    text = value.decode(errors="replace") if isinstance(value, bytes) else str(value)
    text = text.replace("\r\n", "\n").strip()
    return text[:limit]


def _pytest_tmp_root() -> Path:
    configured = os.environ.get("PLASTIC_LAB_PYTEST_TMP")
    if configured:
        root = Path(configured)
    else:
        root = Path.cwd() / "test_runs" / "pytest_evaluator"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _predict(model: Model, task: Task, adapter: FakeAdapter) -> Any:
    predict_task = getattr(model, "predict_task", None)
    if predict_task is not None:
        return predict_task(task, adapter)
    return model.predict(task.input, adapter)


def eval_results_to_json(results: list[EvalResult]) -> list[dict[str, Any]]:
    return [asdict(result) for result in results]
