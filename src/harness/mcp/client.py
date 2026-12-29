"""MCP client: the JSON-RPC session on top of a transport (``initialize``, ``tools/list``,
``tools/call``). See docs/MCP.md for the raw messages.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness.errors import McpConnectionError, McpError
from harness.mcp.transport import STARTUP_TIMEOUT, StdioTransport

log = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-11-25"
"""The version this client asks for. Servers may answer with another version."""
SUPPORTED_VERSIONS = frozenset({"2025-11-25", "2025-06-18", "2025-03-26"})
"""Versions this client accepts in the server's ``initialize`` answer."""
CLIENT_INFO = {"name": "harness", "version": "0.1.0"}
METHOD_NOT_FOUND = -32601


class McpToolInfo(BaseModel):
    """One entry of a ``tools/list`` result."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(alias="inputSchema")


class McpCallResult(BaseModel):
    """A ``tools/call`` result, reduced to what the model needs."""

    model_config = ConfigDict(frozen=True)

    text: str
    """The ``text`` blocks of ``content`` joined with newlines. Other block types
    (``image``, ``audio``, ``resource``) become a short placeholder such as
    ``[image/png content omitted]``."""
    is_error: bool = False


class McpClient:
    """One session with one server: ``connect``, ``list_tools``, ``call_tool``, ``close``.

    Requests are sent one at a time, so at most one is ever waiting for an answer.
    """

    def __init__(self, name: str, transport: StdioTransport) -> None:
        self.name = name
        self.transport = transport
        self.server_info: dict[str, Any] = {}
        self._next_id = 1
        self._has_tools = False

    async def connect(self) -> None:
        await self.transport.start()
        try:
            result = await self._request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": CLIENT_INFO,
                },
                timeout=max(STARTUP_TIMEOUT, self.transport.timeout),
            )
            version = result.get("protocolVersion")
            if version not in SUPPORTED_VERSIONS:
                raise McpConnectionError(
                    f"MCP server {self.name} speaks protocol {version!r}; this client "
                    f"asked for {PROTOCOL_VERSION} and supports {sorted(SUPPORTED_VERSIONS)}"
                )
            self.server_info = dict(result.get("serverInfo") or {})
            self._has_tools = "tools" in (result.get("capabilities") or {})
            await self._notify("notifications/initialized")
        except BaseException:
            await self.transport.close()
            raise

    async def list_tools(self) -> list[McpToolInfo]:
        if not self._has_tools:
            return []
        tools: list[McpToolInfo] = []
        cursor: str | None = None
        while True:
            result = await self._request("tools/list", {"cursor": cursor} if cursor else None)
            try:
                tools.extend(McpToolInfo.model_validate(t) for t in result.get("tools", []))
            except ValidationError as exc:
                raise McpConnectionError(
                    f"MCP server {self.name} sent an invalid tool list: {exc}"
                ) from None
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> McpCallResult:
        result = await self._request("tools/call", {"name": name, "arguments": dict(arguments)})
        blocks = result.get("content") or []
        text = "\n".join(_block_text(block) for block in blocks if isinstance(block, dict))
        return McpCallResult(text=text, is_error=bool(result.get("isError", False)))

    async def close(self) -> None:
        await self.transport.close()

    async def _request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        request_id = self._next_id
        self._next_id += 1
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = dict(params)
        await self.transport.send(message)
        while True:
            reply = await self.transport.receive(timeout)
            if "method" in reply:
                await self._handle_server_message(reply)
                continue
            if reply.get("id") != request_id:
                log.warning(
                    "MCP server %s: ignoring reply to unknown id %r", self.name, reply.get("id")
                )
                continue
            error = reply.get("error")
            if isinstance(error, dict):
                raise McpError(
                    f"MCP server {self.name}: {error.get('message', 'error')} (in {method})",
                    code=int(error.get("code", 0)),
                )
            if "result" not in reply:
                raise McpConnectionError(
                    f"MCP server {self.name} sent a reply with neither result nor error"
                )
            result = reply["result"]
            return result if isinstance(result, dict) else {}

    async def _notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = dict(params)
        await self.transport.send(message)

    async def _handle_server_message(self, message: dict[str, Any]) -> None:
        """A notification (no id) is logged; a request (has an id) is always answered."""
        method = message["method"]
        if "id" not in message:
            log.debug("MCP server %s: notification %s", self.name, method)
            return
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": METHOD_NOT_FOUND, "message": f"Method not found: {method}"}
        await self.transport.send(reply)


def _block_text(block: Mapping[str, Any]) -> str:
    """Text of one content block; a short placeholder for anything that isn't text."""
    kind = block.get("type")
    if kind == "text":
        return str(block.get("text", ""))
    if kind == "resource":
        resource = block.get("resource") or {}
        if "text" in resource:
            return str(resource["text"])
        return f"[resource {resource.get('uri', '')} omitted]"
    mime = block.get("mimeType", "")
    return f"[{kind} {mime} content omitted]".replace("  ", " ")
