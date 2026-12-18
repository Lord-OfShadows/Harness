"""``read_file``: return the text of one file inside the repository."""

from __future__ import annotations

import asyncio
import fnmatch
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.errors import ToolError
from harness.tools.builtin._paths import resolve_inside
from harness.tools.registry import Tool

MAX_FILE_BYTES = 200_000
"""Bigger files are refused: they are rarely source code and would flood the context."""

SECRET_PATTERNS = (".env", ".env.*", "*.pem", "*.key")
"""File names that may hold secrets. Matched case-insensitively against the resolved
name, so a symlink to ``.env`` is caught too."""
SECRET_ALLOWED = frozenset({".env.example"})


class ReadFileArgs(BaseModel):
    """Arguments the model sends to ``read_file``."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="File path, relative to the repository root.")


class ReadFileTool(Tool[ReadFileArgs]):
    """Reads one text file inside ``root``."""

    name = "read_file"
    description = "Read a text file from the repository. The path is relative to the repo root."
    args_model = ReadFileArgs

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    async def run(self, args: ReadFileArgs) -> str:
        """Return the file's text.

        Raises:
            ToolError: outside the repo, a secrets file, missing, a directory, larger
                than ``MAX_FILE_BYTES``, or not UTF-8 text.
        """
        return await asyncio.to_thread(self._read, args.path)

    def _read(self, relative: str) -> str:
        path = resolve_inside(self.root, relative)
        if is_secret_file(path):
            raise ToolError(f"{relative!r} may contain secrets; secret files can't be read")
        if not path.exists():
            raise ToolError(f"{relative!r} does not exist")
        if path.is_dir():
            raise ToolError(f"{relative!r} is a directory; use list_dir")
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ToolError(
                f"{relative!r} is {size:,} bytes, over the {MAX_FILE_BYTES:,}-byte limit"
            )
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ToolError(f"{relative!r} is not UTF-8 text (binary file?)") from None


def is_secret_file(path: Path) -> bool:
    """True for ``.env``, ``.env.*`` (except ``.env.example``), ``*.pem`` and ``*.key``."""
    name = path.name.lower()
    if name in SECRET_ALLOWED:
        return False
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in SECRET_PATTERNS)
