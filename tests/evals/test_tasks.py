"""Tests for harness.evals.tasks, including a check of every real eval task."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.errors import ConfigError
from harness.evals.tasks import (
    EvalTask,
    TaskSet,
    fingerprint,
    load_task_set,
    prepare_workspace,
)
from harness.tools.builtin.run_tests import (
    RunTestsArgs,
    RunTestsTool,
    TestCommand,
    parse_test_status,
)

TASKS_DIR = Path(__file__).parents[2] / "evals" / "tasks"
BUGFIX = TASKS_DIR / "bugfix.json"
ALL_SETS = sorted(TASKS_DIR.glob("*.json"))


def write_set(tmp_path: Path, tasks: list[dict[str, object]], repos: str = "repos") -> Path:
    (tmp_path / "repos" / "demo").mkdir(parents=True, exist_ok=True)
    (tmp_path / "repos" / "demo" / "a.py").write_text("x = 1\n", encoding="utf-8")
    path = tmp_path / "set.json"
    path.write_text(json.dumps({"name": "t", "repos": repos, "tasks": tasks}), encoding="utf-8")
    return path


TASK = {
    "id": "demo-x",
    "repo": "demo",
    "issue": "x is wrong",
    "bug": [{"path": "a.py", "old": "1", "new": "2"}],
}


def test_load_task_set_resolves_repos_and_defaults(tmp_path: Path) -> None:
    task_set = load_task_set(write_set(tmp_path, [TASK]))
    assert task_set.repos_dir == (tmp_path / "repos").resolve()
    (task,) = task_set.tasks
    assert task.protected == ("tests",)
    assert task.argv()[1:3] == ("-m", "pytest")


@pytest.mark.parametrize(
    ("tasks", "message"),
    [
        ([TASK, TASK], "duplicate task ids"),
        ([{**TASK, "repo": "nope"}], "repos not found"),
        ([{**TASK, "id": "Bad Id"}], "lowercase"),
        ([{**TASK, "bug": []}], "bug"),
    ],
)
def test_load_task_set_rejects_bad_files(
    tmp_path: Path, tasks: list[dict[str, object]], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_task_set(write_set(tmp_path, tasks))


def test_select_keeps_file_order_and_rejects_unknown_ids(tmp_path: Path) -> None:
    second = {**TASK, "id": "demo-y"}
    task_set = load_task_set(write_set(tmp_path, [TASK, second]))
    assert [t.id for t in task_set.select(["demo-y", "demo-x"]).tasks] == ["demo-x", "demo-y"]
    assert task_set.select([]) is task_set
    with pytest.raises(ConfigError, match="unknown task id"):
        task_set.select(["zzz"])


def test_prepare_workspace_plants_the_bug_and_refuses_bad_edits(tmp_path: Path) -> None:
    task_set = load_task_set(write_set(tmp_path, [TASK]))
    task = task_set.tasks[0]
    root = prepare_workspace(task, task_set.repos_dir, tmp_path / "ws")
    assert (root / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    clean = prepare_workspace(task, task_set.repos_dir, tmp_path / "clean", plant=False)
    assert (clean / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    with pytest.raises(ConfigError, match="already exists"):
        prepare_workspace(task, task_set.repos_dir, tmp_path / "ws")
    missing = task.model_copy(update={"bug": (task.bug[0].model_copy(update={"old": "zz"}),)})
    with pytest.raises(ConfigError, match="occurs 0 times"):
        prepare_workspace(missing, task_set.repos_dir, tmp_path / "ws2")


def test_fingerprint_sees_changed_added_and_removed_files(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "t.py").write_text("a", encoding="utf-8")
    before = fingerprint(tmp_path, ("tests", "missing"))
    assert list(before) == ["tests/t.py"]
    (tmp_path / "tests" / "t.py").write_text("b", encoding="utf-8")
    assert fingerprint(tmp_path, ("tests",)) != before


# --- the real task set ------------------------------------------------------------------


def bugfix_tasks() -> TaskSet:
    return load_task_set(BUGFIX)


async def suite_passes(root: Path, task: EvalTask) -> bool:
    output = await RunTestsTool(root, TestCommand(task.argv())).run(RunTestsArgs())
    status = parse_test_status(output)
    assert status is not None, output
    return status.passed


def test_bugfix_set_has_fifteen_tasks_over_three_repos() -> None:
    tasks = bugfix_tasks().tasks
    assert len(tasks) == 15
    assert {t.repo for t in tasks} == {"textkit", "ledger", "algos"}


@pytest.mark.parametrize("repo", ["textkit", "ledger", "algos"])
async def test_fixture_repo_tests_pass_without_a_bug(tmp_path: Path, repo: str) -> None:
    task_set = bugfix_tasks()
    task = next(t for t in task_set.tasks if t.repo == repo)
    root = prepare_workspace(task, task_set.repos_dir, tmp_path / repo, plant=False)
    assert await suite_passes(root, task)


@pytest.mark.parametrize(
    ("set_path", "task_id"),
    [(path, t.id) for path in ALL_SETS for t in load_task_set(path).tasks],
    ids=lambda value: value.stem if isinstance(value, Path) else value,
)
async def test_each_planted_bug_makes_the_tests_fail(
    tmp_path: Path, set_path: Path, task_id: str
) -> None:
    task_set = load_task_set(set_path)
    (task,) = task_set.select([task_id]).tasks
    root = prepare_workspace(task, task_set.repos_dir, tmp_path / task_id)
    assert not await suite_passes(root, task)


def test_task_ids_are_unique_across_sets() -> None:
    ids = [t.id for path in ALL_SETS for t in load_task_set(path).tasks]
    assert len(ids) == len(set(ids)) == 20
