from __future__ import annotations

from plastic_lab.adapters import FakeAdapter
from plastic_lab.evals import aggregate_scores, evaluate_old_vs_new, pytest_evaluator_stub, score_output
from plastic_lab.model_interface import FakeModel
from plastic_lab.tasks import Task


def test_evaluator_compares_old_and_new_outputs_by_split() -> None:
    tasks = [
        Task(id="target", family="arithmetic", split="target_eval", input=2, expected=3, metadata={}),
        Task(id="regression", family="arithmetic", split="regression", input=4, expected=4, metadata={}),
    ]

    results = evaluate_old_vs_new(FakeModel(), FakeAdapter(offset=0), FakeAdapter(offset=1), tasks)
    aggregate = aggregate_scores(results)

    assert results[0].task_id == "target"
    assert results[0].input == 2
    assert results[0].old_output == 2
    assert results[0].new_output == 3
    assert results[0].old_score == 0.0
    assert results[0].new_score == 1.0
    assert results[0].expected_output == 3
    assert results[0].delta == 1.0
    assert results[0].changed_behavior is True
    assert results[0].improvement is True
    assert results[0].passed is True
    assert results[1].regression_failure is True
    assert aggregate["target_eval"]["delta"] == 1.0
    assert aggregate["regression"]["delta"] == -1.0


def test_normalized_exact_match_ignores_trailing_whitespace_and_outer_blank_lines() -> None:
    assert score_output("\n\ndef f():\n    return 1   \n", "def f():\n    return 1") == 1.0
    assert score_output("def f():\n    return 2", "def f():\n    return 1") == 0.0


def test_pytest_evaluator_stub_is_explicitly_not_implemented() -> None:
    task = Task(
        id="pytest-pass",
        family="coding",
        split="target_eval",
        input="",
        expected="",
        metadata={"test_code": "def test_add_one():\n    assert add_one(1) == 2"},
    )

    score, notes = pytest_evaluator_stub("def add_one(x):\n    return x + 1", task)

    assert score == 1.0
    assert "pytest_pass" in notes


def test_pytest_evaluator_scores_failing_function() -> None:
    task = Task(
        id="pytest-fail",
        family="coding",
        split="target_eval",
        input="",
        expected="",
        metadata={"test_code": "def test_add_one():\n    assert add_one(1) == 2"},
    )

    score, notes = pytest_evaluator_stub("def add_one(x):\n    return x", task)

    assert score == 0.0
    assert "pytest_fail" in notes


def test_pytest_evaluator_scores_syntax_error() -> None:
    task = Task(
        id="pytest-syntax",
        family="coding",
        split="target_eval",
        input="",
        expected="",
        metadata={"timeout_seconds": 5, "test_code": "def test_bad():\n    assert bad() == 1"},
    )

    score, notes = pytest_evaluator_stub("def bad(:\n    return 1", task)

    assert score == 0.0
    assert "pytest_fail" in notes


def test_pytest_evaluator_times_out() -> None:
    task = Task(
        id="pytest-timeout",
        family="coding",
        split="target_eval",
        input="",
        expected="",
        metadata={
            "timeout_seconds": 0.5,
            "test_code": "def test_hangs():\n    hangs()",
        },
    )

    score, notes = pytest_evaluator_stub("def hangs():\n    while True:\n        pass", task)

    assert score == 0.0
    assert "pytest_timeout" in notes
