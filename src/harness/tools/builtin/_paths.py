"""Keeping tool paths inside the repository root."""

from __future__ import annotations

from pathlib import Path

from harness.errors import ToolError


def resolve_inside(root: Path, relative: str) -> Path:
    """Resolve ``relative`` against ``root`` and check the result is still inside it.

    ``root`` must already be resolved. ``..``, absolute paths and symlinks pointing
    outside are all refused, because ``resolve()`` follows symlinks before the check.

    Raises:
        ToolError: the path is absolute or ends up outside ``root``.
    """
    if Path(relative).is_absolute():
        raise ToolError(f"{relative!r} is absolute; use a path relative to the repo root")
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ToolError(f"{relative!r} is outside the repository")
    return target
