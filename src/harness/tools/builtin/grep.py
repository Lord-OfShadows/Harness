"""``grep``: search file contents in the repository with a regular expression (D-40)."""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.errors import ToolError
from harness.tools.builtin._paths import resolve_inside
from harness.tools.builtin.list_dir import NOISE_DIRS
from harness.tools.builtin.read_file import MAX_FILE_BYTES, is_secret_file
from harness.tools.registry import Tool

MAX_MATCHES = 100
MAX_LINE_CHARS = 200


class GrepArgs(BaseModel):
    """Arguments the model sends to ``grep``."""

    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(description="Python regular expression to search for.")
    path: str = Field(
        default=".", description="File or directory to search, relative to the repo root."
    )
    glob: str = Field(
        default="", description="Only search files whose name matches, e.g. '*.go'. Empty: all."
    )
    ignore_case: bool = Field(default=False, description="Match case-insensitively.")


class GrepTool(Tool[GrepArgs]):
    """Searches text files inside ``root``."""

    name = "grep"
    description = (
        "Search file contents with a regular expression. Returns matching lines as "
        "'path:line: text'. Use it to find where something is defined or used."
    )
    args_model = GrepArgs

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    async def run(self, args: GrepArgs) -> str:
        return await asyncio.to_thread(self._grep, args)

    def _grep(self, args: GrepArgs) -> str:
        try:
            regex = re.compile(args.pattern, re.IGNORECASE if args.ignore_case else 0)
        except re.error as exc:
            raise ToolError(f"invalid regular expression {args.pattern!r}: {exc}") from None
        start = resolve_inside(self.root, args.path)
        if not start.exists():
            raise ToolError(f"{args.path!r} does not exist")

        hits: list[str] = []
        total = 0
        for file in self._files(start, args.glob):
            for number, line in _matching_lines(file, regex):
                total += 1
                if len(hits) < MAX_MATCHES:
                    where = file.relative_to(self.root).as_posix()
                    hits.append(f"{where}:{number}: {_shorten(line.strip())}")
        if not hits:
            return "no matches"
        if total > len(hits):
            hits.append(f"... {total - len(hits)} more match(es) not shown; narrow the search")
        return "\n".join(hits)

    def _files(self, start: Path, glob: str) -> Iterator[Path]:
        if start.is_file():
            candidates: Iterator[Path] = iter([start])
        else:
            candidates = _walk(start)
        for file in candidates:
            if glob and not fnmatch.fnmatch(file.name, glob):
                continue
            # A symlink may point outside the repo or at a secret file: check the target.
            real = file.resolve()
            if not real.is_relative_to(self.root) or is_secret_file(real):
                continue
            yield file


def _walk(directory: Path) -> Iterator[Path]:
    for current, dirs, files in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if d not in NOISE_DIRS)
        for name in sorted(files):
            yield Path(current, name)


def _matching_lines(file: Path, regex: re.Pattern[str]) -> Iterator[tuple[int, str]]:
    try:
        if file.stat().st_size > MAX_FILE_BYTES:
            return
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return  # unreadable or binary: skip quietly, like grep -I
    for number, line in enumerate(text.splitlines(), start=1):
        if regex.search(line):
            yield number, line


def _shorten(line: str) -> str:
    return line if len(line) <= MAX_LINE_CHARS else line[: MAX_LINE_CHARS - 3] + "..."
