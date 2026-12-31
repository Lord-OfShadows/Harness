"""Bug-fix eval tasks: a fixture repo, edits that plant a bug, and an issue text (D-74).

A task set is one JSON file::

    {"name": "bugfix", "repos": "../repos", "tasks": [
        {"id": "textkit-slug-digits", "repo": "textkit",
         "issue": "Numbers disappear from slugs ...",
         "bug": [{"path": "textkit/slug.py", "old": "[a-z0-9]+", "new": "[a-z]+"}]}
    ]}

``repos`` is relative to the file. A task passes if, after the agent's run, the
harness's own run of ``test_command`` passes and no ``protected`` file changed.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from harness.errors import ConfigError

DEFAULT_TEST_COMMAND = ("{python}", "-m", "pytest", "-q", "-p", "no:cacheprovider")
COPY_IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc")


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BugEdit(_Strict):
    path: str
    old: str = Field(min_length=1)
    new: str


class EvalTask(_Strict):
    id: str
    repo: str
    issue: str = Field(min_length=1)
    bug: tuple[BugEdit, ...] = Field(min_length=1)
    test_command: tuple[str, ...] = DEFAULT_TEST_COMMAND
    protected: tuple[str, ...] = ("tests",)
    """Paths (files or folders) the agent must not change."""

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", value):
            raise ValueError("ids are lowercase letters, digits and hyphens")
        return value

    def argv(self) -> tuple[str, ...]:
        """``test_command`` with ``{python}`` replaced by this interpreter."""
        return tuple(sys.executable if part == "{python}" else part for part in self.test_command)


class TaskSet(_Strict):
    name: str
    repos_dir: Path
    tasks: tuple[EvalTask, ...]

    def select(self, ids: list[str]) -> TaskSet:
        """Only the tasks named in ``ids`` (all if empty), in file order.

        Raises:
            ConfigError: for an id no task has.
        """
        if not ids:
            return self
        known = {task.id for task in self.tasks}
        unknown = [i for i in ids if i not in known]
        if unknown:
            raise ConfigError(f"unknown task id(s): {', '.join(unknown)}")
        return self.model_copy(update={"tasks": tuple(t for t in self.tasks if t.id in ids)})


class _TaskFile(_Strict):
    name: str
    repos: str = "../repos"
    tasks: tuple[EvalTask, ...] = Field(min_length=1)


def load_task_set(path: Path) -> TaskSet:
    """Read and check a task file: ids are unique and every repo exists.

    Raises:
        ConfigError: if the file can't be read or is invalid.
    """
    try:
        data = _TaskFile.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise ConfigError(f"can't load eval tasks from {path}: {exc}") from None
    repos_dir = (path.parent / data.repos).resolve()
    ids = [task.id for task in data.tasks]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ConfigError(f"duplicate task ids in {path}: {', '.join(duplicates)}")
    missing = sorted({t.repo for t in data.tasks if not (repos_dir / t.repo).is_dir()})
    if missing:
        raise ConfigError(f"repos not found in {repos_dir}: {', '.join(missing)}")
    return TaskSet(name=data.name, repos_dir=repos_dir, tasks=data.tasks)


def prepare_workspace(task: EvalTask, repos_dir: Path, dest: Path, *, plant: bool = True) -> Path:
    """Copy the task's repo to ``dest`` and plant the bug (unless ``plant`` is false).

    Raises:
        ConfigError: if ``dest`` exists or an edit's ``old`` text doesn't occur exactly
            once (the task file is out of date with the repo).
    """
    if dest.exists():
        raise ConfigError(f"workspace {dest} already exists")
    shutil.copytree(repos_dir / task.repo, dest, ignore=COPY_IGNORE)
    if plant:
        for edit in task.bug:
            path = dest / edit.path
            text = path.read_text(encoding="utf-8")
            count = text.count(edit.old)
            if count != 1:
                raise ConfigError(
                    f"task {task.id}: {edit.old!r} occurs {count} times in {edit.path}, not once"
                )
            path.write_text(text.replace(edit.old, edit.new), encoding="utf-8")
    return dest


def fingerprint(root: Path, paths: tuple[str, ...]) -> dict[str, str]:
    """sha256 of every file under ``paths`` (relative to ``root``), by relative path."""
    found: dict[str, str] = {}
    for relative in paths:
        base = root / relative
        files = [base] if base.is_file() else sorted(base.rglob("*")) if base.exists() else []
        for file in files:
            if file.is_file() and "__pycache__" not in file.parts:
                key = file.relative_to(root).as_posix()
                found[key] = hashlib.sha256(file.read_bytes()).hexdigest()
    return found
