"""Tests for harness.tools.builtin.read_file.ReadFileTool (repo fixture in conftest)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from harness.errors import ToolError
from harness.tools.builtin.read_file import MAX_FILE_BYTES, ReadFileArgs, ReadFileTool
from harness.types import RAW_ARGUMENTS_KEY
from tests.tools.conftest import symlink_or_skip


async def _read(repo: Path, path: str) -> str:
    return await ReadFileTool(repo).run(ReadFileArgs(path=path))


async def test_reads_file_relative_to_root(repo: Path) -> None:
    assert await _read(repo, "README.md") == "# demo\n"


async def test_reads_file_in_subdirectory(repo: Path) -> None:
    assert await _read(repo, "src/pkg/mod.py") == "x = 1\n"


async def test_parent_traversal_outside_root_raises_tool_error(repo: Path) -> None:
    with pytest.raises(ToolError, match="outside the repository"):
        await _read(repo, "../secret.txt")


async def test_traversal_that_comes_back_inside_is_allowed(repo: Path) -> None:
    assert await _read(repo, "src/../README.md") == "# demo\n"


async def test_absolute_path_outside_root_raises_tool_error(repo: Path) -> None:
    with pytest.raises(ToolError, match="absolute"):
        await _read(repo, str(repo.parent / "secret.txt"))


async def test_symlink_pointing_outside_root_raises_tool_error(repo: Path) -> None:
    symlink_or_skip(repo / "link.txt", repo.parent / "secret.txt")
    with pytest.raises(ToolError, match="outside the repository"):
        await _read(repo, "link.txt")


async def test_missing_file_raises_tool_error(repo: Path) -> None:
    with pytest.raises(ToolError, match="does not exist"):
        await _read(repo, "nope.py")


async def test_directory_path_raises_tool_error_suggesting_list_dir(repo: Path) -> None:
    with pytest.raises(ToolError, match="list_dir"):
        await _read(repo, "src")


async def test_non_utf8_file_raises_tool_error(repo: Path) -> None:
    (repo / "blob.bin").write_bytes(b"\xff\xfe\x00\x81")
    with pytest.raises(ToolError, match="not UTF-8"):
        await _read(repo, "blob.bin")


async def test_file_over_size_limit_raises_tool_error(repo: Path) -> None:
    (repo / "big.txt").write_text("a" * (MAX_FILE_BYTES + 1), encoding="utf-8")
    with pytest.raises(ToolError, match="limit"):
        await _read(repo, "big.txt")


def test_args_reject_raw_arguments_key() -> None:
    with pytest.raises(ValidationError):
        ReadFileArgs.model_validate({RAW_ARGUMENTS_KEY: "{bad json"})


@pytest.mark.parametrize(
    "name", [".env", ".env.local", ".env.production", ".ENV", "server.pem", "private.key"]
)
async def test_secret_files_are_refused(repo: Path, name: str) -> None:
    (repo / name).write_text("SECRET=1\n", encoding="utf-8")
    with pytest.raises(ToolError, match="secret"):
        await _read(repo, name)


async def test_secret_files_in_subdirectories_are_refused(repo: Path) -> None:
    (repo / "src" / ".env").write_text("SECRET=1\n", encoding="utf-8")
    with pytest.raises(ToolError, match="secret"):
        await _read(repo, "src/.env")


async def test_missing_secret_file_is_refused_without_revealing_existence(repo: Path) -> None:
    with pytest.raises(ToolError, match="secret"):
        await _read(repo, ".env")


async def test_env_example_is_allowed(repo: Path) -> None:
    (repo / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    assert await _read(repo, ".env.example") == "GEMINI_API_KEY=\n"


@pytest.mark.parametrize("name", ["env.py", "keys.py", "environment.md", "pem.txt"])
async def test_similar_names_are_not_treated_as_secrets(repo: Path, name: str) -> None:
    (repo / name).write_text("ok", encoding="utf-8")
    assert await _read(repo, name) == "ok"


async def test_symlink_to_secret_file_is_refused(repo: Path) -> None:
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    symlink_or_skip(repo / "config.txt", repo / ".env")
    with pytest.raises(ToolError, match="secret"):
        await _read(repo, "config.txt")
