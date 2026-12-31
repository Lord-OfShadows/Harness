"""Tests for harness.memory.notes."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.memory.notes import (
    MAX_NOTE_CHARS,
    MAX_NOTES_CHARS,
    NotesStore,
    RememberTool,
    memory_dir_for,
)
from harness.tools.registry import ToolRegistry
from harness.types import ToolCall


def test_memory_dir_is_per_checkout(tmp_path: Path) -> None:
    a, b = tmp_path / "a" / "repo", tmp_path / "b" / "repo"
    assert memory_dir_for(a, tmp_path / "mem").name.startswith("repo-")
    assert memory_dir_for(a, tmp_path / "mem") != memory_dir_for(b, tmp_path / "mem")
    assert memory_dir_for(a, tmp_path / "mem") == memory_dir_for(a, tmp_path / "mem")


def test_missing_file_has_no_notes(tmp_path: Path) -> None:
    assert NotesStore(tmp_path / "notes.md").notes() == []


def test_add_appends_dated_notes_on_one_line(tmp_path: Path) -> None:
    store = NotesStore(tmp_path / "m" / "notes.md")
    store.add("tests:  run `go test ./...`\nfrom the root")
    store.add("config lives in conf/")
    notes = store.notes()
    assert len(notes) == 2
    assert notes[0].endswith(": tests: run `go test ./...` from the root")
    assert notes[1].endswith(": config lives in conf/")
    assert store.path.read_text(encoding="utf-8").count("\n") == 2


@pytest.mark.parametrize("note", ["", "   ", "x" * (MAX_NOTE_CHARS + 1)])
def test_add_rejects_empty_or_long_notes(tmp_path: Path, note: str) -> None:
    with pytest.raises(ValueError):
        NotesStore(tmp_path / "notes.md").add(note)


def test_add_drops_oldest_notes_past_the_limit(tmp_path: Path) -> None:
    store = NotesStore(tmp_path / "notes.md")
    dropped = sum(store.add(f"note {i} " + "x" * 250) for i in range(30))
    notes = store.notes()
    assert dropped == 30 - len(notes) > 0
    assert sum(len(n) + 3 for n in notes) <= MAX_NOTES_CHARS
    assert "note 29 " in notes[-1]


def test_clear_removes_the_file(tmp_path: Path) -> None:
    store = NotesStore(tmp_path / "notes.md")
    store.add("x")
    store.clear()
    store.clear()
    assert store.notes() == []


async def test_remember_tool_saves_and_reports_errors(tmp_path: Path) -> None:
    store = NotesStore(tmp_path / "notes.md")
    registry = ToolRegistry()
    registry.register(RememberTool(store))
    ok = await registry.execute(ToolCall(id="1", name="remember", arguments={"note": "hi"}))
    assert (ok.output, ok.is_error) == ("saved", False)
    bad = await registry.execute(ToolCall(id="2", name="remember", arguments={"note": " "}))
    assert bad.is_error and "empty" in bad.output
    assert len(store.notes()) == 1
