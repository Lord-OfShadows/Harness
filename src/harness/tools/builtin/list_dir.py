"""``list_dir``: list the entries of one directory inside the repository."""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.errors import ToolError
from harness.tools.builtin._paths import resolve_inside
from harness.tools.registry import Tool

NOISE_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)
"""Directories hidden from listings: tool caches and dependencies, never source."""
MAX_ENTRIES = 500


class ListDirArgs(BaseModel):
    """Arguments the model sends to ``list_dir``."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(default=".", description="Directory path, relative to the repository root.")


class ListDirTool(Tool[ListDirArgs]):
    """Lists one directory inside ``root``."""

    name = "list_dir"
    description = (
        "List the files and subdirectories of a directory in the repository. "
        "The path is relative to the repo root; use '.' for the root."
    )
    args_model = ListDirArgs

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    async def run(self, args: ListDirArgs) -> str:
        """One entry per line, sorted, directories marked with a trailing ``/``.

        Noise directories (``NOISE_DIRS``) are hidden; other dotfiles are shown. An
        empty directory says so. Past ``MAX_ENTRIES`` the rest are counted, not listed.

        Raises:
            ToolError: outside the repo, missing, or a file.
        """
        return await asyncio.to_thread(self._list, args.path)

    def _list(self, relative: str) -> str:
        path = resolve_inside(self.root, relative)
        if not path.exists():
            raise ToolError(f"{relative!r} does not exist")
        if not path.is_dir():
            raise ToolError(f"{relative!r} is a file; use read_file")
        names = sorted(
            f"{entry.name}/" if entry.is_dir() else entry.name
            for entry in path.iterdir()
            if not (entry.is_dir() and entry.name in NOISE_DIRS)
        )
        if not names:
            return "(empty directory)"
        shown = names[:MAX_ENTRIES]
        if len(names) > MAX_ENTRIES:
            shown.append(f"... and {len(names) - MAX_ENTRIES} more")
        return "\n".join(shown)
