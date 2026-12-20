"""The tasks with hidden tests are well-formed, and the summary counts correctly."""

import re

import task_eval
from task_eval import Result, load_tasks, summarize


def test_tasks_are_complete():
    tasks = load_tasks()
    assert len(tasks) == 12
    for task in tasks:
        assert f"Crate name: `{task.name}`" in task.spec
        assert f"use {task.name}::" in task.hidden and task.n_tests >= 2
        assert "pub " in task.reference
        # The model must not see the tests.
        assert "#[test]" not in task.prompt and task.spec in task.prompt


def test_summary_counts_a_task_only_when_all_tests_pass():
    results = [
        Result("a", compiles=True, fits_api=True, passed=4, n_tests=4),
        Result("b", compiles=True, passed=2, n_tests=4),
        Result("c", n_tests=3),
    ]
    summary = summarize("m", results)
    assert summary["solved"] == 1 / 3
    assert summary["tests_passed"] == 0.5
    assert summary["compiles"] == 2 / 3


def test_an_answer_without_a_crate_fails_without_the_sandbox():
    result = task_eval.check(load_tasks()[0], {"src/lib.rs": "fn f() {}"})
    assert not result.ok and not result.compiles


def test_passed_tests_are_counted_over_all_runs():
    log = "test result: ok. 1 passed; 0 failed\n\ntest result: FAILED. 0 passed; 1 failed\n"
    assert re.findall(task_eval._PASSED, log) == ["1", "0"]
