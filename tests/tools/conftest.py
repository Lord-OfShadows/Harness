"""Fixtures for tool tests: a small repo in tmp_path, and a symlink helper."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """``tmp_path/repo`` with a few files; ``tmp_path/secret.txt`` sits outside it."""
    root = tmp_path / "repo"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "README.md").write_text("# demo\n", encoding="utf-8")
    (root / "src" / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / "empty").mkdir()
    (tmp_path / "secret.txt").write_text("do not read", encoding="utf-8")
    return root


def symlink_or_skip(link: Path, target: Path) -> None:
    """Create a symlink, or skip the test where the OS doesn't allow it (Windows without
    Developer Mode).
    """
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        pytest.skip(f"cannot create symlinks here: {exc}")
