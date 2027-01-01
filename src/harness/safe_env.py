"""Environments for child processes: an allowlist for MCP servers (D-79)."""

from __future__ import annotations

import sys
from collections.abc import Mapping

POSIX_VARS = ("HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER", "LANG", "LC_ALL", "TMPDIR")
WINDOWS_VARS = (
    "APPDATA",
    "COMSPEC",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOCALAPPDATA",
    "PATH",
    "PATHEXT",
    "PROCESSOR_ARCHITECTURE",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERNAME",
    "USERPROFILE",
    "WINDIR",
)
"""What a program needs to start and find its home, temp and cache folders; the same
idea as the MCP SDK's ``DEFAULT_INHERITED_ENV_VARS``, plus locale and temp names."""


def inherited_env(base: Mapping[str, str], *, windows: bool | None = None) -> dict[str, str]:
    """Only the allowlisted variables of ``base``, matched case-insensitively on Windows.

    Values starting with ``()`` (exported shell functions) are skipped.
    """
    on_windows = sys.platform == "win32" if windows is None else windows
    allowed = {name.upper() for name in (WINDOWS_VARS if on_windows else POSIX_VARS)}
    return {
        name: value
        for name, value in base.items()
        if (name.upper() if on_windows else name) in allowed and not value.startswith("()")
    }
