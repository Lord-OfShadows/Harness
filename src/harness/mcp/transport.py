"""stdio transport: one MCP server subprocess, newline-delimited JSON in both directions.

The transport only moves JSON objects; it knows nothing about JSON-RPC ids or methods
(that's ``client.py``). See docs/MCP.md for what the messages look like.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from harness.errors import McpConnectionError
from harness.process import kill_tree, new_group

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 30.0
STARTUP_TIMEOUT = 120.0
"""Wait for the first answer (``initialize``). Wrappers like ``uvx`` and ``npx`` download
the server on first use, which can take well over ``DEFAULT_TIMEOUT``."""
EXIT_GRACE = 5.0
"""Seconds a server gets to exit after its stdin closes, before it is killed."""
LINE_LIMIT = 16 * 1024 * 1024
"""Longest message accepted. asyncio's default (64 KiB) is too small for big results."""


class StdioTransport:
    """Starts ``command`` as a subprocess and exchanges JSON lines over its stdin/stdout.

    ``env`` is the server's whole environment; the caller builds it (D-46).
    """

    def __init__(
        self,
        command: str,
        args: Sequence[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.command = command
        self.args = tuple(args)
        self.env = dict(env) if env is not None else None
        self.timeout = timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._closed = False
        self._label = Path(command).name

    async def start(self) -> None:
        if self._proc is not None or self._closed:
            raise RuntimeError("transport already started")
        path = self.env.get("PATH") if self.env is not None else None
        # which() finds npx.cmd and the like on Windows, where exec needs the full name.
        program = shutil.which(self.command, path=path) or self.command
        try:
            self._proc = await asyncio.create_subprocess_exec(
                program,
                *self.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self.env,
                limit=LINE_LIMIT,
                **new_group(),
            )
        except OSError as exc:
            raise McpConnectionError(f"can't start MCP server {self.command!r}: {exc}") from None
        assert self._proc.stderr is not None
        self._stderr_task = asyncio.create_task(self._drain_stderr(self._proc.stderr))

    async def send(self, message: Mapping[str, Any]) -> None:
        proc = self._running()
        assert proc.stdin is not None
        line = json.dumps(message, ensure_ascii=False) + "\n"
        try:
            proc.stdin.write(line.encode("utf-8"))
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise McpConnectionError(
                f"MCP server {self._label} closed its input ({exc.__class__.__name__})"
            ) from None

    async def receive(self, timeout: float | None = None) -> dict[str, Any]:
        """The next message; ``timeout`` overrides ``self.timeout`` for this call."""
        proc = self._running()
        assert proc.stdout is not None
        limit = self.timeout if timeout is None else timeout
        while True:
            try:
                line = await asyncio.wait_for(proc.stdout.readline(), limit)
            except TimeoutError:
                raise McpConnectionError(
                    f"no answer from MCP server {self._label} in {limit:g} s"
                ) from None
            except ValueError:  # the line is longer than LINE_LIMIT
                raise McpConnectionError(
                    f"MCP server {self._label} sent a message over {LINE_LIMIT:,} bytes"
                ) from None
            if not line:
                code = await self._exit_code()
                status = f" (exit code {code})" if code is not None else ""
                raise McpConnectionError(f"MCP server {self._label} exited{status}")
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                message = json.loads(text)
            except json.JSONDecodeError:
                message = None
            if not isinstance(message, dict):
                raise McpConnectionError(
                    f"MCP server {self._label} sent something that isn't a JSON-RPC "
                    f"message: {text[:200]!r}"
                )
            return message

    async def close(self) -> None:
        self._closed = True
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.close()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), EXIT_GRACE)
            # Also after a clean exit: a wrapper (npx, uvx) may leave its server behind.
            await kill_tree(proc)
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stderr_task
            self._stderr_task = None

    def _running(self) -> asyncio.subprocess.Process:
        if self._closed:
            raise McpConnectionError(f"MCP server {self._label} is closed")
        if self._proc is None:
            raise RuntimeError("transport not started")
        return self._proc

    async def _exit_code(self) -> int | None:
        assert self._proc is not None
        try:
            return await asyncio.wait_for(self._proc.wait(), 1.0)
        except TimeoutError:
            return None

    async def _drain_stderr(self, stderr: asyncio.StreamReader) -> None:
        """Keep reading the server's stderr so a chatty server never blocks on a full
        pipe. Lines go to the log at DEBUG (``-vv`` shows them). The stream is passed
        in, not read from ``self._proc``: ``close`` may clear that before this starts."""
        while True:
            try:
                line = await stderr.readline()
            except ValueError:  # an over-long line: skip what's buffered and go on
                continue
            if not line:
                return
            log.debug("[%s] %s", self._label, line.decode("utf-8", errors="replace").rstrip())
