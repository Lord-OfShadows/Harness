"""Tests for code_search.chunking."""

from pathlib import Path

import pytest

from code_search import chunking
from code_search.chunking import MAX_CHUNK_LINES, WINDOW_OVERLAP, Chunk, chunk_file, line_windows
from tests.code_search.conftest import SAMPLE_FILES, SAMPLE_REPO

GO = """package master

import "time"

// LeaseDuration is how long a lease lasts.
// It is renewed by heartbeats.
const LeaseDuration = 60 * time.Second

// unrelated comment

func GrantLease(server string) *Lease {
\treturn &Lease{Primary: server}
}

// Renew extends the lease.
func (l *Lease) Renew(now time.Time) bool {
\treturn true
}

func (s Set[T]) Add(v T) {}

type (
\tLease struct{ Primary string }
\tID    int
)

var A, B, C, D int
"""

PY = '''"""Module doc."""

import os


# Retry helper.
@decorator
@other
def retry(fn):
    return fn()


class Policy(Base):
    """Doc."""

    def delay(self):
        return 1


x = retry(print)
'''


def kinds_and_names(chunks: list[Chunk]) -> list[tuple[str, str, int, int]]:
    return [(c.kind, c.name, c.start_line, c.end_line) for c in chunks]


def numbered(count: int) -> str:
    return "\n".join(f"line {i}" for i in range(1, count + 1)) + "\n"


def test_empty_or_blank_file_gives_no_chunks() -> None:
    assert chunk_file("a.go", "") == []
    assert chunk_file("a.py", "\n  \n\t\n") == []
    assert chunk_file("a.md", "\n\n") == []


def test_go_declarations_with_doc_comments_and_blocks() -> None:
    assert kinds_and_names(chunk_file("m/lease.go", GO)) == [
        ("block", "", 1, 3),
        ("const", "LeaseDuration", 5, 7),
        ("block", "", 9, 9),  # a comment separated by a blank line stays on its own
        ("function", "GrantLease", 11, 13),
        ("method", "Lease.Renew", 15, 18),
        ("method", "Set.Add", 20, 20),
        ("type", "Lease, ID", 22, 25),
        ("var", "A, B, C, ...", 27, 27),
    ]


def test_go_method_name_is_receiver_dot_method_without_star() -> None:
    names = [c.name for c in chunk_file("x.go", GO) if c.kind == "method"]
    assert names == ["Lease.Renew", "Set.Add"]


def test_python_functions_and_classes_include_decorators_and_comments() -> None:
    assert kinds_and_names(chunk_file("retry.py", PY)) == [
        ("block", "", 1, 3),
        ("function", "retry", 6, 10),
        ("class", "Policy", 13, 17),
        ("block", "", 20, 20),
    ]


def test_long_python_class_is_split_into_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chunking, "MAX_CHUNK_LINES", 4)
    source = (
        "class Big:\n"
        '    """Doc."""\n'
        "    limit = 3\n"
        "\n"
        "    # The first one.\n"
        "    def first(self):\n"
        "        return 1\n"
        "\n"
        "    @property\n"
        "    def second(self):\n"
        "        return 2\n"
    )
    assert kinds_and_names(chunk_file("big.py", source)) == [
        ("class", "Big", 1, 3),
        ("method", "Big.first", 5, 7),
        ("method", "Big.second", 9, 11),
    ]


def test_long_declaration_becomes_overlapping_windows_keeping_its_name() -> None:
    body = "".join(f"\tx{i} := {i}\n" for i in range(150))
    source = f"package p\n\nfunc Long() {{\n{body}}}\n"
    chunks = chunk_file("long.go", source)
    assert chunks[0].kind == "block"
    windows = chunks[1:]
    step = MAX_CHUNK_LINES - WINDOW_OVERLAP
    assert [(c.kind, c.name) for c in windows] == [("function", "Long")] * 2
    assert [(c.start_line, c.end_line) for c in windows] == [
        (3, 3 + MAX_CHUNK_LINES - 1),
        (3 + step, 154),
    ]


def test_unknown_suffix_uses_line_windows() -> None:
    chunks = chunk_file("notes.md", "# Title\n\nSome text.\n")
    assert kinds_and_names(chunks) == [("window", "", 1, 3)]


def test_file_with_syntax_error_falls_back_to_line_windows() -> None:
    assert kinds_and_names(chunk_file("bad.py", "def f(:\n    pass\n")) == [("window", "", 1, 2)]
    assert kinds_and_names(chunk_file("bad.go", "package p\nfunc {\n")) == [("window", "", 1, 2)]


def test_line_numbers_are_one_based_inclusive_and_text_matches_the_file() -> None:
    lines = GO.split("\n")
    for chunk in chunk_file("m/lease.go", GO):
        assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])


def test_line_windows_short_file_is_one_chunk() -> None:
    assert kinds_and_names(line_windows("a.txt", numbered(5))) == [("window", "", 1, 5)]
    assert line_windows("a.txt", numbered(5))[0].text == numbered(5).rstrip("\n")


def test_line_windows_step_and_overlap_and_first_line_offset() -> None:
    step = MAX_CHUNK_LINES - WINDOW_OVERLAP
    chunks = line_windows("a.txt", numbered(2 * step + 30), first_line=11, kind="block", name="n")
    assert [(c.start_line, c.end_line) for c in chunks] == [
        (11, 10 + MAX_CHUNK_LINES),
        (11 + step, 10 + step + MAX_CHUNK_LINES),
        (11 + 2 * step, 10 + 2 * step + 30),  # the last window ends at the last line
    ]
    assert {(c.kind, c.name) for c in chunks} == {("block", "n")}
    assert line_windows("a.txt", "\n\n\n") == []


def test_chunks_the_whole_sample_repo_without_errors() -> None:
    for rel in SAMPLE_FILES:
        text = (SAMPLE_REPO / rel).read_text(encoding="utf-8")
        chunks = chunk_file(rel, text)
        assert chunks, rel
        assert all(c.path == rel for c in chunks)
    names = {
        c.name for c in chunk_file("master/lease.go", (SAMPLE_REPO / "master/lease.go").read_text())
    }
    assert {"Lease", "GrantLease", "Lease.Renew", "Lease.Expired"} <= names


def test_chunking_this_repo_never_raises() -> None:
    """Every .py file in Harness itself: real code with long functions and classes."""
    root = Path(__file__).parents[2]
    for path in [*root.glob("src/**/*.py"), *root.glob("servers/**/*.py")]:
        text = path.read_text(encoding="utf-8")
        chunks = chunk_file(path.name, text)
        assert all(c.end_line - c.start_line < MAX_CHUNK_LINES for c in chunks), path
        lines = text.split("\n")
        assert all(c.text == "\n".join(lines[c.start_line - 1 : c.end_line]) for c in chunks)
