"""``read_file``: return the text of one file inside the repository."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.tools.registry import Tool


class ReadFileArgs(BaseModel):
    """Arguments the model sends to ``read_file``.

    Decide whether to add more fields, e.g. ``start_line`` / ``end_line`` so the model
    can read part of a large file instead of all of it.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="File path, relative to the repository root.")


class ReadFileTool(Tool[ReadFileArgs]):
    """Reads one text file inside ``root``."""

    name = "read_file"
    description = "Read a text file from the repository. The path is relative to the repo root."
    args_model = ReadFileArgs

    def __init__(self, root: Path) -> None:
        """Store the repository root. Every path is resolved against it.

        Store it resolved (``root.resolve()``) so later containment checks compare
        absolute, symlink-free paths.
        """
        raise NotImplementedError("TODO(Arjun): store the resolved root")

    async def run(self, args: ReadFileArgs) -> str:
        """Return the file's contents.

        Behaviour:
            - Resolve ``root / args.path`` and check that the result is still inside
              ``root``. ``../../etc/passwd``, an absolute path, or a symlink pointing
              outside must all be refused.
            - Return the text, decoded as UTF-8.

        Edge cases (each raises ``ToolError`` with a message the model can act on):
            - Path outside the repo.
            - File does not exist, or is a directory (suggest ``list_dir``).
            - Not valid UTF-8 (probably binary): refuse, or decode with replacement?
            - Very large file: refuse above a size limit, or truncate and say so?

        Reading a file blocks; for large files consider ``asyncio.to_thread``.
        """
        raise NotImplementedError("TODO(Arjun): read the file safely")
