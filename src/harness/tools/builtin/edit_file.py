"""``edit_file``: replace one exact piece of text in a file, or create a new file (D-39)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.errors import ToolError
from harness.tools.builtin._paths import resolve_inside
from harness.tools.builtin.read_file import MAX_FILE_BYTES, is_secret_file
from harness.tools.registry import Tool


class EditFileArgs(BaseModel):
    """Arguments the model sends to ``edit_file``."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="File path, relative to the repository root.")
    old_text: str = Field(
        description=(
            "Exact text to replace, including whitespace and indentation. It must appear "
            "exactly once in the file; include surrounding lines to make it unique. "
            "Use an empty string to create a new file."
        )
    )
    new_text: str = Field(description="Text to put in its place (the whole file when creating).")


class EditFileTool(Tool[EditFileArgs]):
    """Edits or creates one text file inside ``root``."""

    name = "edit_file"
    description = (
        "Edit a file by replacing one exact piece of text with new text, or create a new "
        "file by passing an empty old_text. Read the file first so old_text matches exactly."
    )
    args_model = EditFileArgs

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    async def run(self, args: EditFileArgs) -> str:
        return await asyncio.to_thread(self._edit, args.path, args.old_text, args.new_text)

    def _edit(self, relative: str, old: str, new: str) -> str:
        path = resolve_inside(self.root, relative)
        if is_secret_file(path):
            raise ToolError(f"{relative!r} may contain secrets; secret files can't be edited")
        if path.is_dir():
            raise ToolError(f"{relative!r} is a directory")
        if old == "":
            return self._create(path, relative, new)
        if not path.exists():
            raise ToolError(f"{relative!r} does not exist; pass an empty old_text to create it")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ToolError(f"{relative!r} is over the {MAX_FILE_BYTES:,}-byte limit")
        try:
            # newline="" keeps \r\n as it is, so a Windows file is written back unchanged.
            with path.open(encoding="utf-8", newline="") as file:
                text = file.read()
        except UnicodeDecodeError:
            raise ToolError(f"{relative!r} is not UTF-8 text (binary file?)") from None
        if "\r\n" in text:
            old, new = _crlf(old), _crlf(new)
        count = text.count(old)
        if count == 0:
            raise ToolError(
                f"old_text was not found in {relative!r}; read the file and copy the text "
                "exactly, including indentation"
            )
        if count > 1:
            raise ToolError(
                f"old_text appears {count} times in {relative!r}; include more surrounding "
                "lines so it matches exactly once"
            )
        path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="")
        return f"edited {relative}: replaced {_lines(old)} line(s) with {_lines(new)}"

    def _create(self, path: Path, relative: str, content: str) -> str:
        if path.exists():
            raise ToolError(
                f"{relative!r} already exists; to change it, pass the text to replace as old_text"
            )
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise ToolError(f"new file would be over the {MAX_FILE_BYTES:,}-byte limit")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="")
        return f"created {relative} ({_lines(content)} line(s))"


def _crlf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


def _lines(text: str) -> int:
    return len(text.splitlines()) if text else 0
