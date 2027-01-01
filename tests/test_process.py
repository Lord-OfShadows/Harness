"""Tests for harness.process: killing a child and the processes it started.

The trees use system programs (``cmd`` + ``ping``, ``sh`` + ``sleep``): a venv's
``python.exe`` on Windows is a launcher whose job object would kill the children for us.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time

from harness.process import kill_tree, new_group


def tree_command(marker: int) -> tuple[str, ...]:
    """A shell that starts a long-lived child; ``marker`` makes the child findable."""
    if sys.platform == "win32":
        return ("cmd.exe", "/c", f"ping -n {marker} 127.0.0.1 > nul")
    return ("sh", "-c", f"sleep {marker} & wait")


def find_child(marker: int, timeout: float = 15) -> int:
    """The pid of the process ``tree_command(marker)`` started."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sys.platform == "win32":
            query = (
                "(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'PING.EXE' -and "
                f"$_.CommandLine -like '*-n {marker} *' }}).ProcessId"
            )
            args = ["powershell", "-NoProfile", "-Command", query]
        else:
            args = ["pgrep", "-f", f"^sleep {marker}$"]
        out = subprocess.run(args, capture_output=True, text=True, check=False).stdout.split()
        if out:
            return int(out[0])
        time.sleep(0.3)
    raise AssertionError(f"child with marker {marker} never started")


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def gone_within(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not alive(pid):
            return True
        time.sleep(0.1)
    return False


async def test_kill_tree_kills_the_grandchild_too() -> None:
    marker = 61 + os.getpid() % 1000
    proc = await asyncio.create_subprocess_exec(*tree_command(marker), **new_group())
    child = await asyncio.to_thread(find_child, marker)
    assert alive(child)
    await kill_tree(proc)
    await kill_tree(proc)  # a second call is harmless
    assert proc.returncode is not None
    assert gone_within(child, 10)
