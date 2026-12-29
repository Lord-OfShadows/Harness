"""Tests for harness.tools.builtin.edit_file."""

from pathlib import Path

import pytest

from harness.errors import ToolError
from harness.tools.builtin.edit_file import EditFileArgs, EditFileTool
from harness.tools.builtin.read_file import MAX_FILE_BYTES
from tests.tools.conftest import symlink_or_skip


async def edit(root: Path, path: str, old: str, new: str) -> str:
    return await EditFileTool(root).run(EditFileArgs(path=path, old_text=old, new_text=new))


async def test_replaces_text_that_occurs_once(repo: Path) -> None:
    mod = repo / "src" / "pkg" / "mod.py"
    mod.write_text("def f():\n    return 1\n", encoding="utf-8")
    out = await edit(repo, "src/pkg/mod.py", "    return 1\n", "    x = 2\n    return x\n")
    assert mod.read_text(encoding="utf-8") == "def f():\n    x = 2\n    return x\n"
    assert out == "edited src/pkg/mod.py: replaced 1 line(s) with 2"


async def test_text_not_found_is_an_error_and_file_unchanged(repo: Path) -> None:
    with pytest.raises(ToolError, match="not found"):
        await edit(repo, "README.md", "# nope", "# yes")
    assert (repo / "README.md").read_text(encoding="utf-8") == "# demo\n"


async def test_ambiguous_text_is_an_error(repo: Path) -> None:
    (repo / "dup.txt").write_text("a\na\n", encoding="utf-8")
    with pytest.raises(ToolError, match="appears 2 times"):
        await edit(repo, "dup.txt", "a", "b")
    assert (repo / "dup.txt").read_text(encoding="utf-8") == "a\na\n"


async def test_keeps_windows_line_endings(repo: Path) -> None:
    crlf = repo / "win.txt"
    crlf.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    await edit(repo, "win.txt", "one\ntwo\n", "uno\ndos\n")
    assert crlf.read_bytes() == b"uno\r\ndos\r\nthree\r\n"


async def test_empty_old_text_creates_new_file_and_parents(repo: Path) -> None:
    out = await edit(repo, "new/dir/file.py", "", "print('hi')\n")
    assert (repo / "new" / "dir" / "file.py").read_text(encoding="utf-8") == "print('hi')\n"
    assert out == "created new/dir/file.py (1 line(s))"


async def test_create_refuses_existing_file(repo: Path) -> None:
    with pytest.raises(ToolError, match="already exists"):
        await edit(repo, "README.md", "", "overwritten")
    assert (repo / "README.md").read_text(encoding="utf-8") == "# demo\n"


async def test_edit_missing_file_suggests_create(repo: Path) -> None:
    with pytest.raises(ToolError, match="empty old_text to create"):
        await edit(repo, "missing.py", "x", "y")


@pytest.mark.parametrize("name", [".env", ".env.local", "server.key", "cert.pem"])
async def test_refuses_secret_files(repo: Path, name: str) -> None:
    with pytest.raises(ToolError, match="secrets"):
        await edit(repo, name, "", "TOKEN=x")
    assert not (repo / name).exists()


async def test_refuses_paths_outside_repo(repo: Path) -> None:
    with pytest.raises(ToolError, match="outside"):
        await edit(repo, "../escape.txt", "", "x")
    with pytest.raises(ToolError, match="absolute"):
        await edit(repo, str(repo / "README.md"), "# demo", "x")


async def test_refuses_symlink_pointing_outside(repo: Path) -> None:
    symlink_or_skip(repo / "link.txt", repo.parent / "secret.txt")
    with pytest.raises(ToolError, match="outside"):
        await edit(repo, "link.txt", "do not read", "changed")
    assert (repo.parent / "secret.txt").read_text(encoding="utf-8") == "do not read"


async def test_refuses_directory(repo: Path) -> None:
    with pytest.raises(ToolError, match="directory"):
        await edit(repo, "src", "", "x")


async def test_refuses_binary_and_oversized_files(repo: Path) -> None:
    (repo / "bin.dat").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ToolError, match="UTF-8"):
        await edit(repo, "bin.dat", "x", "y")
    (repo / "big.txt").write_text("x" * (MAX_FILE_BYTES + 1), encoding="utf-8")
    with pytest.raises(ToolError, match="limit"):
        await edit(repo, "big.txt", "x", "y")
    with pytest.raises(ToolError, match="limit"):
        await edit(repo, "huge.txt", "", "x" * (MAX_FILE_BYTES + 1))
