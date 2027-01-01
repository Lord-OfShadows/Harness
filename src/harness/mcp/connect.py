"""Starting every configured MCP server and collecting its tools (D-48)."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack

from harness.errors import McpConnectionError, McpError
from harness.mcp.client import McpClient
from harness.mcp.config import McpServerConfig
from harness.mcp.tool import McpTool
from harness.mcp.transport import StdioTransport
from harness.safe_env import inherited_env


def server_env(config: McpServerConfig, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """A few safe variables of ours (``PATH``, home and temp folders; D-79), plus the
    config's ``env``: anything else a server needs must be passed on purpose."""
    return {**inherited_env(os.environ if base is None else base), **config.env}


async def connect_servers(
    configs: list[McpServerConfig],
    stack: AsyncExitStack,
    *,
    on_error: Callable[[str, Exception], None],
) -> list[McpTool]:
    """Connect to each server, register its close on ``stack``, and return all tools.

    A server that fails to start or answer is reported through ``on_error(name, exc)``
    and skipped: one broken server shouldn't stop a run that may not need it.
    """
    tools: list[McpTool] = []
    for config in configs:
        transport = StdioTransport(config.command, config.args, env=server_env(config))
        client = McpClient(config.name, transport)
        try:
            await client.connect()
        except (McpConnectionError, McpError) as exc:
            on_error(config.name, exc)
            continue
        stack.push_async_callback(client.close)
        try:
            infos = await client.list_tools()
        except (McpConnectionError, McpError) as exc:
            on_error(config.name, exc)
            continue
        tools.extend(McpTool(client, info) for info in infos)
    return tools
