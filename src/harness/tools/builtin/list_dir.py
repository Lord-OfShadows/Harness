"""``list_dir``: list the entries of one directory inside the repository."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.tools.registry import Tool


class ListDirArgs(BaseModel):
    """Arguments the model sends to ``list_dir``.

    Decide whether to add a ``recursive`` / ``max_depth`` option, and whether hidden
    entries are shown.
    """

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
        """Store the repository root, resolved, as in ``ReadFileTool``.

        If both tools need the same "resolve and check it's inside root" logic, write it
        once (a shared helper) rather than twice.
        """
        raise NotImplementedError("TODO(Arjun): store the resolved root")

    async def run(self, args: ListDirArgs) -> str:
        """Return one entry per line, sorted, with directories marked (e.g. a trailing
        ``/``), so the output is stable and easy for the model to read.

        Edge cases (each raises ``ToolError``):
            - Path outside the repo (same rules as ``read_file``).
            - Path does not exist, or is a file (suggest ``read_file``).

        Open questions:
            - Hide noise such as ``.git/``, ``.venv/``, ``__pycache__/``,
              ``node_modules/``? Hard-coded list, or respect ``.gitignore``?
            - Empty directory: return an empty string, or a short note saying it is
              empty? (An empty result can confuse the model.)
            - Huge directory: cap the number of entries and say how many were left out?
        """
        raise NotImplementedError("TODO(Arjun): list the directory safely")
