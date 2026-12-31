"""Project notes: short facts the agent saves with ``remember`` and reads on every run (D-64).

Notes live outside the repository, in ``~/.harness/memory/<repo name>-<path hash>/notes.md``,
one ``- `` line per note, so they never end up in the repo's commits or in ``grep`` results.
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.errors import ToolError
from harness.tools.registry import Tool

DEFAULT_MEMORY_DIR = Path.home() / ".harness" / "memory"
MAX_NOTE_CHARS = 300
MAX_NOTES_CHARS = 4_000
"""All notes together; the oldest are dropped past this, so the prompt stays small."""


def memory_dir_for(repo: Path, base: Path = DEFAULT_MEMORY_DIR) -> Path:
    """``base/<repo name>-<first 12 hex chars of sha256(resolved path)>``."""
    resolved = repo.resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    return base / f"{resolved.name or 'root'}-{digest}"


class NotesStore:
    """The notes file of one repository."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def for_repo(cls, repo: Path, base: Path = DEFAULT_MEMORY_DIR) -> NotesStore:
        return cls(memory_dir_for(repo, base) / "notes.md")

    def notes(self) -> list[str]:
        """The saved notes, oldest first, without the ``- `` prefix."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [line[2:] for line in lines if line.startswith("- ")]

    def add(self, note: str) -> int:
        """Append ``note`` (dated), dropping the oldest notes past ``MAX_NOTES_CHARS``.

        Returns how many old notes were dropped.

        Raises:
            ValueError: if the note is empty or longer than ``MAX_NOTE_CHARS``.
        """
        text = " ".join(note.split())
        if not text:
            raise ValueError("the note is empty")
        if len(text) > MAX_NOTE_CHARS:
            raise ValueError(f"notes are at most {MAX_NOTE_CHARS} characters, got {len(text)}")
        notes = [*self.notes(), f"{date.today().isoformat()}: {text}"]
        dropped = 0
        while len(notes) > 1 and sum(len(n) + 3 for n in notes) > MAX_NOTES_CHARS:
            notes.pop(0)
            dropped += 1
        self._write(notes)
        return dropped

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

    def _write(self, notes: list[str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(f"- {n}\n" for n in notes), encoding="utf-8")
        tmp.replace(self.path)


class RememberArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str = Field(
        description=(
            f"One fact worth knowing in future runs on this repository, at most "
            f"{MAX_NOTE_CHARS} characters. Never secrets."
        )
    )


class RememberTool(Tool[RememberArgs]):
    """Saves a note for future runs on this repository."""

    name = "remember"
    description = (
        "Save a short note for future runs on this repository: how to build or test it, "
        "where things live, a pitfall you hit. Notes are shown to you at the start of every "
        "run. Save facts that stay true, not a log of what you changed in this run; don't "
        "save what the code or README already says, or anything secret."
    )
    args_model = RememberArgs

    def __init__(self, store: NotesStore) -> None:
        self.store = store

    async def run(self, args: RememberArgs) -> str:
        try:
            dropped = await asyncio.to_thread(self.store.add, args.note)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        if dropped:
            return f"saved; the {dropped} oldest note(s) were dropped to stay under the limit"
        return "saved"
