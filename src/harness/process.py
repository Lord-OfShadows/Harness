"""Stopping a child process together with everything it started (D-80).

Wrappers such as ``npx``, ``uvx`` or ``go test`` start processes of their own; killing
only the direct child leaves those running. On POSIX the child gets its own session, so
its whole process group can be killed; on Windows ``taskkill /T`` walks the tree.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
from typing import Any


def new_group() -> dict[str, Any]:
    """Keyword arguments for ``create_subprocess_exec`` that make ``kill_tree`` work."""
    return {} if sys.platform == "win32" else {"start_new_session": True}


async def kill_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill ``proc`` and its descendants, then wait for ``proc``. Safe to call twice."""
    if sys.platform == "win32":
        if proc.returncode is None:
            with contextlib.suppress(OSError):
                taskkill = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/F",
                    "/T",
                    "/PID",
                    str(proc.pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await taskkill.wait()
    else:
        # The group outlives its leader, so this runs even if proc already exited.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    await proc.wait()
