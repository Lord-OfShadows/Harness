"""Tests for harness.tools.builtin.list_dir.ListDirTool (repo fixture in conftest)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from harness.errors import ToolError
from harness.tools.builtin import list_dir
from harness.tools.builtin.list_dir import ListDirArgs, ListDirTool
from harness.types import RAW_ARGUMENTS_KEY
from tests.tools.conftest import symlink_or_skip


async def _list(repo: Path, path: str = ".") -> str:
    return await ListDirTool(repo).run(ListDirArgs(path=path))


async def test_lists_root_by_default(repo: Path) -> None:
    assert await ListDirTool(repo).run(ListDirArgs()) == "README.md\nempty/\nsrc/"


async def test_entries_sorted_and_directories_marked(repo: Path) -> None:
    (repo / "b.txt").write_text("", encoding="utf-8")
    (repo / "a.txt").write_text("", encoding="utf-8")
    assert (await _list(repo)).splitlines() == ["README.md", "a.txt", "b.txt", "empty/", "src/"]


async def test_lists_subdirectory(repo: Path) -> None:
    assert await _list(repo, "src/pkg") == "mod.py"


async def test_parent_traversal_outside_root_raises_tool_error(repo: Path) -> None:
    with pytest.raises(ToolError, match="outside the repository"):
        await _list(repo, "..")


async def test_symlinked_directory_outside_root_raises_tool_error(repo: Path) -> None:
    symlink_or_skip(repo / "escape", repo.parent)
    with pytest.raises(ToolError, match="outside the repository"):
        await _list(repo, "escape")


async def test_missing_directory_raises_tool_error(repo: Path) -> None:
    with pytest.raises(ToolError, match="does not exist"):
        await _list(repo, "nope")


async def test_file_path_raises_tool_error_suggesting_read_file(repo: Path) -> None:
    with pytest.raises(ToolError, match="read_file"):
        await _list(repo, "README.md")


async def test_empty_directory_says_so(repo: Path) -> None:
    assert await _list(repo, "empty") == "(empty directory)"


async def test_noise_directories_hidden_but_dotfiles_shown(repo: Path) -> None:
    (repo / "__pycache__").mkdir()
    (repo / ".gitignore").write_text("", encoding="utf-8")
    listing = (await _list(repo)).splitlines()
    assert ".git/" not in listing and "__pycache__/" not in listing
    assert ".gitignore" in listing


async def test_long_listing_is_capped(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(list_dir, "MAX_ENTRIES", 2)
    lines = (await _list(repo)).splitlines()
    assert lines == ["README.md", "empty/", "... and 1 more"]


def test_args_reject_raw_arguments_key() -> None:
    with pytest.raises(ValidationError):
        ListDirArgs.model_validate({RAW_ARGUMENTS_KEY: "{bad json"})
