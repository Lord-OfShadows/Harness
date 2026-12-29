"""Tests for harness.mcp.client: the real SDK test server for normal behaviour, raw
hand-written servers for what a well-behaved server never does."""

from collections.abc import AsyncIterator

import pytest

from harness.errors import McpConnectionError, McpError
from harness.mcp.client import McpCallResult, McpClient
from harness.mcp.transport import StdioTransport
from tests.mcp.conftest import raw_server


@pytest.fixture
async def client(
    server_command: tuple[str, list[str]], server_env: dict[str, str]
) -> AsyncIterator[McpClient]:
    command, args = server_command
    client = McpClient("test", StdioTransport(command, args, env=server_env))
    await client.connect()
    yield client
    await client.close()


async def raw_client(body: str, env: dict[str, str]) -> McpClient:
    command, args = raw_server(body)
    client = McpClient("raw", StdioTransport(command, args, env=env, timeout=10))
    await client.connect()
    return client


# --- against the real SDK server ------------------------------------------------------


async def test_connect_does_handshake_and_lists_three_tools(client: McpClient) -> None:
    assert client.server_info == {"name": "test-server", "version": "1.0.0"}
    tools = await client.list_tools()
    assert [t.name for t in tools] == ["echo", "add", "fail"]
    add = tools[1]
    assert add.description == "Add two integers."
    assert add.input_schema["required"] == ["a", "b"]


async def test_call_tool_returns_text(client: McpClient) -> None:
    assert await client.call_tool("add", {"a": 2, "b": 3}) == McpCallResult(text="5")
    assert await client.call_tool("echo", {"text": "hi\nthere"}) == McpCallResult(text="hi\nthere")


async def test_tool_failure_is_result_with_is_error_not_exception(client: McpClient) -> None:
    result = await client.call_tool("fail", {"reason": "x"})
    assert result.is_error
    assert "fail" in result.text
    unknown = await client.call_tool("nope", {})
    assert unknown == McpCallResult(text="Unknown tool: nope", is_error=True)


async def test_unknown_method_raises_mcp_error_with_code(client: McpClient) -> None:
    with pytest.raises(McpError, match="Method not found") as info:
        await client._request("no/such/method")
    assert info.value.code == -32601
    assert await client.call_tool("add", {"a": 1, "b": 1}) == McpCallResult(text="2")


# --- raw servers ----------------------------------------------------------------------


async def test_unsupported_protocol_version_is_rejected(server_env: dict[str, str]) -> None:
    with pytest.raises(McpConnectionError, match="1999-01-01"):
        await raw_client("handshake(version='1999-01-01')\nrecv()", server_env)


async def test_server_without_tools_capability_has_no_tools(server_env: dict[str, str]) -> None:
    client = await raw_client("handshake(capabilities={})\nrecv()", server_env)
    assert await client.list_tools() == []
    await client.close()


async def test_server_notifications_are_skipped_while_waiting(server_env: dict[str, str]) -> None:
    body = """
handshake()
msg = recv()
send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"data": "log"}})
send({"jsonrpc": "2.0", "id": 999, "result": {}})
send({"jsonrpc": "2.0", "id": msg["id"], "result": {"content": [{"type": "text", "text": "ok"}]}})
recv()
"""
    client = await raw_client(body, server_env)
    assert await client.call_tool("t", {}) == McpCallResult(text="ok")
    await client.close()


async def test_server_ping_request_is_answered(server_env: dict[str, str]) -> None:
    body = """
handshake()
msg = recv()
send({"jsonrpc": "2.0", "id": "p1", "method": "ping"})
pong = recv()
send({"jsonrpc": "2.0", "id": "s1", "method": "sampling/createMessage", "params": {}})
refusal = recv()
text = json.dumps([pong, refusal])
send({"jsonrpc": "2.0", "id": msg["id"], "result": {"content": [{"type": "text", "text": text}]}})
recv()
"""
    client = await raw_client(body, server_env)
    result = await client.call_tool("t", {})
    import json

    pong, refusal = json.loads(result.text)
    assert pong == {"jsonrpc": "2.0", "id": "p1", "result": {}}
    assert refusal["id"] == "s1"
    assert refusal["error"]["code"] == -32601
    await client.close()


async def test_list_tools_follows_next_cursor(server_env: dict[str, str]) -> None:
    body = """
handshake()
schema = {"type": "object"}
first = recv()
assert "params" not in first, first
send({"jsonrpc": "2.0", "id": first["id"], "result": {
    "tools": [{"name": "a", "inputSchema": schema}], "nextCursor": "page2"}})
second = recv()
assert second["params"] == {"cursor": "page2"}, second
send({"jsonrpc": "2.0", "id": second["id"], "result": {
    "tools": [{"name": "b", "inputSchema": schema}]}})
recv()
"""
    client = await raw_client(body, server_env)
    assert [t.name for t in await client.list_tools()] == ["a", "b"]
    await client.close()


async def test_non_text_content_becomes_placeholder(server_env: dict[str, str]) -> None:
    body = """
handshake()
msg = recv()
send({"jsonrpc": "2.0", "id": msg["id"], "result": {"content": [
    {"type": "text", "text": "chart:"},
    {"type": "image", "data": "AAAA", "mimeType": "image/png"},
    {"type": "resource", "resource": {"uri": "file:///a.txt", "text": "inline text"}},
    {"type": "resource", "resource": {"uri": "file:///b.bin", "blob": "AAAA"}},
]}})
recv()
"""
    client = await raw_client(body, server_env)
    result = await client.call_tool("t", {})
    assert result.text == (
        "chart:\n[image image/png content omitted]\ninline text\n[resource file:///b.bin omitted]"
    )
    await client.close()


async def test_reply_without_result_or_error_is_a_connection_error(
    server_env: dict[str, str],
) -> None:
    body = "handshake()\nmsg = recv()\nsend({'jsonrpc': '2.0', 'id': msg['id']})\nrecv()"
    client = await raw_client(body, server_env)
    with pytest.raises(McpConnectionError, match="neither result nor error"):
        await client.call_tool("t", {})
    await client.close()


async def test_server_dying_mid_call_is_a_connection_error(server_env: dict[str, str]) -> None:
    client = await raw_client("handshake()\nrecv()\nsys.exit(1)", server_env)
    with pytest.raises(McpConnectionError, match="exited"):
        await client.call_tool("t", {})
    await client.close()


async def test_initialize_waits_startup_timeout_not_request_timeout(
    server_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow first answer (uvx downloading the server) gets STARTUP_TIMEOUT."""
    monkeypatch.setattr("harness.mcp.client.STARTUP_TIMEOUT", 3.0)
    command, args = raw_server("import time\ntime.sleep(1.0)\nhandshake()\ntime.sleep(30)")
    client = McpClient("raw", StdioTransport(command, args, env=server_env, timeout=0.3))
    await client.connect()
    with pytest.raises(McpConnectionError, match=r"in 0\.3 s"):
        await client._request("tools/list")
    await client.close()
