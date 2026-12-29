"""Tests for harness.tools.builtin.grep."""

from pathlib import Path

import pytest

from harness.errors import ToolError
from harness.tools.builtin.grep import MAX_LINE_CHARS, MAX_MATCHES, GrepArgs, GrepTool
from tests.tools.conftest import symlink_or_skip


async def grep(root: Path, pattern: str, **kwargs: object) -> str:
    return await GrepTool(root).run(GrepArgs(pattern=pattern, **kwargs))  # type: ignore[arg-type]


@pytest.fixture
def code(repo: Path) -> Path:
    (repo / "src" / "pkg" / "mod.py").write_text("def add(a, b):\n    return a + b\n")
    (repo / "src" / "main.go").write_text("func Add(a, b int) int {\n\treturn a + b\n}\n")
    return repo


async def test_finds_matches_with_path_and_line_number(code: Path) -> None:
    assert await grep(code, r"return a \+ b") == (
        "src/main.go:2: return a + b\nsrc/pkg/mod.py:2: return a + b"
    )


async def test_ignore_case(code: Path) -> None:
    assert await grep(code, "def ADD") == "no matches"
    assert await grep(code, "def ADD", ignore_case=True) == "src/pkg/mod.py:1: def add(a, b):"


async def test_glob_filters_by_file_name(code: Path) -> None:
    assert await grep(code, "return", glob="*.go") == "src/main.go:2: return a + b"


async def test_path_limits_search_to_a_directory_or_file(code: Path) -> None:
    assert await grep(code, "return", path="src/pkg") == "src/pkg/mod.py:2: return a + b"
    assert await grep(code, "func", path="src/main.go") == "src/main.go:1: func Add(a, b int) int {"


async def test_skips_noise_dirs_binary_and_secret_files(code: Path) -> None:
    (code / ".git" / "config").write_text("needle\n")
    (code / "node_modules").mkdir()
    (code / "node_modules" / "x.js").write_text("needle\n")
    (code / "blob.bin").write_bytes(b"needle\xff\xfe")
    (code / ".env").write_text("needle=secret\n")
    (code / "ok.txt").write_text("needle\n")
    assert await grep(code, "needle") == "ok.txt:1: needle"


async def test_skips_symlink_pointing_outside(code: Path) -> None:
    symlink_or_skip(code / "link.txt", code.parent / "secret.txt")
    assert await grep(code, "do not read") == "no matches"


async def test_caps_matches_and_says_how_many_more(repo: Path) -> None:
    (repo / "many.txt").write_text("hit\n" * (MAX_MATCHES + 7))
    lines = (await grep(repo, "hit")).splitlines()
    assert len(lines) == MAX_MATCHES + 1
    assert lines[-1] == "... 7 more match(es) not shown; narrow the search"


async def test_shortens_long_lines(repo: Path) -> None:
    (repo / "long.txt").write_text("needle" + "x" * 1000 + "\n")
    [line] = (await grep(repo, "needle")).splitlines()
    assert line.endswith("...")
    assert len(line) == len("long.txt:1: ") + MAX_LINE_CHARS


async def test_invalid_regex_is_an_error(repo: Path) -> None:
    with pytest.raises(ToolError, match="invalid regular expression"):
        await grep(repo, "(unclosed")


async def test_missing_or_outside_path_is_an_error(repo: Path) -> None:
    with pytest.raises(ToolError, match="does not exist"):
        await grep(repo, "x", path="nope")
    with pytest.raises(ToolError, match="outside"):
        await grep(repo, "x", path="..")
