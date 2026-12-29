"""Wrapping an MCP server's tool as a Harness ``Tool``, so the registry, the permission
policy and the loop treat it exactly like a built-in one.
"""

from __future__ import annotations

import hashlib
import re

from pydantic import BaseModel, ConfigDict

from harness.errors import McpConnectionError, McpError, ToolError
from harness.mcp.client import McpClient, McpToolInfo
from harness.tools.registry import Tool, strip_titles
from harness.types import ToolSpec

UNSAFE = re.compile(r"[^a-z0-9_]")
MAX_NAME = 64


class McpArgs(BaseModel):
    """Accepts any arguments: the server validates them against its own schema.

    ``ToolRegistry.execute`` validates arguments with ``args_model`` before calling
    ``run``. Built-in tools have a Pydantic model; an MCP tool only has a JSON Schema,
    so this model lets every key through (``extra="allow"``) and ``run`` passes them on
    with ``model_dump()``. A wrong argument then comes back from the server as an
    ``isError`` result, which the model sees like any other tool error.
    """

    model_config = ConfigDict(extra="allow")


def mcp_tool_name(server: str, tool: str) -> str:
    """The name the model sees: ``<server>__<tool>``, e.g. ``code_search__search``.

    Lowercased, with anything outside ``[a-z0-9_]`` turned into ``_``; names over 64
    characters are cut and end in a hash of the full name, so they stay unique.
    """
    name = UNSAFE.sub("_", f"{server}__{tool}".lower())
    if len(name) <= MAX_NAME:
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"{name[: MAX_NAME - 9]}_{digest}"


class McpTool(Tool[McpArgs]):
    """One tool of one connected MCP server."""

    args_model = McpArgs

    def __init__(self, client: McpClient, info: McpToolInfo) -> None:
        self.client = client
        self.info = info
        self.name = mcp_tool_name(client.name, info.name)
        self.description = info.description or f"{info.name} from MCP server {client.name}"

    def spec(self) -> ToolSpec:
        """The server's ``inputSchema``, minus ``$schema`` and ``title`` keys (D-48)."""
        schema = strip_titles(self.info.input_schema)
        schema.pop("$schema", None)
        schema.setdefault("type", "object")
        return ToolSpec(name=self.name, description=self.description, parameters=schema)

    async def run(self, args: McpArgs) -> str:
        try:
            result = await self.client.call_tool(self.info.name, args.model_dump())
        except (McpError, McpConnectionError) as exc:
            raise ToolError(f"MCP server {self.client.name} failed: {exc}") from None
        if result.is_error:
            raise ToolError(result.text or f"{self.info.name} failed (no message from server)")
        return result.text
