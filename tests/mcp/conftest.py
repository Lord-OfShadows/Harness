"""Fixtures for MCP tests: how to start the real test server."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

TEST_SERVER = Path(__file__).parent.parent / "fixtures" / "mcp_test_server.py"


@pytest.fixture(autouse=True)
def short_exit_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Servers that ignore EOF are killed after 0.5 s instead of 5 s, to keep tests quick."""
    monkeypatch.setattr("harness.mcp.transport.EXIT_GRACE", 0.5)


@pytest.fixture
def server_command() -> tuple[str, list[str]]:
    """``(command, args)`` that start ``tests/fixtures/mcp_test_server.py`` (tools:
    ``echo(text)``, ``add(a, b)``, ``fail(reason)``, which always errors)."""
    return sys.executable, [str(TEST_SERVER)]


@pytest.fixture
def server_env() -> dict[str, str]:
    """A minimal environment that lets the server start on every OS."""
    keep = (
        *("PATH", "PYTHONPATH", "VIRTUAL_ENV", "HOME", "TEMP", "TMP"),
        # Without SYSTEMDRIVE, Windows creates a literal "%SystemDrive%" folder in the cwd.
        *("SYSTEMROOT", "SYSTEMDRIVE", "USERPROFILE", "LOCALAPPDATA", "APPDATA"),
    )
    return {name: os.environ[name] for name in keep if name in os.environ}


RAW_SERVER_PRELUDE = """
import json, sys
def send(msg):
    sys.stdout.write(json.dumps(msg) + "\\n"); sys.stdout.flush()
def recv():
    line = sys.stdin.readline()
    return json.loads(line) if line else None
def handshake(version="2025-11-25", capabilities=None):
    msg = recv()
    send({"jsonrpc": "2.0", "id": msg["id"], "result": {
        "protocolVersion": version,
        "capabilities": {"tools": {}} if capabilities is None else capabilities,
        "serverInfo": {"name": "raw", "version": "0"}}})
    recv()  # notifications/initialized
"""


def raw_server(body: str) -> tuple[str, list[str]]:
    """``(command, args)`` for a hand-written server: ``RAW_SERVER_PRELUDE`` (``send``,
    ``recv``, ``handshake``) followed by ``body``."""
    return sys.executable, ["-c", RAW_SERVER_PRELUDE + body]
