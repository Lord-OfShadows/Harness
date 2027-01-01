"""Tests for harness.mcp.tool and harness.mcp.connect, against the real test server."""

import json
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from pathlib import Path

import pytest

from harness.mcp.client import McpClient, McpToolInfo
from harness.mcp.config import McpServerConfig
from harness.mcp.connect import connect_servers, server_env
from harness.mcp.tool import McpTool, mcp_tool_name
from harness.mcp.transport import StdioTransport
from harness.tools.registry import ToolRegistry
from harness.types import ToolCall, ToolSpec


@pytest.fixture
async def tools(
    server_command: tuple[str, list[str]], server_env: dict[str, str]
) -> AsyncIterator[dict[str, McpTool]]:
    command, args = server_command
    client = McpClient("test", StdioTransport(command, args, env=server_env))
    await client.connect()
    yield {info.name: McpTool(client, info) for info in await client.list_tools()}
    await client.close()


# --- names ----------------------------------------------------------------------------


def test_tool_name_is_prefixed_with_server() -> None:
    assert mcp_tool_name("code_search", "search") == "code_search__search"


def test_tool_name_replaces_unsafe_characters() -> None:
    assert mcp_tool_name("gh", "Get-Issue.v2") == "gh__get_issue_v2"


def test_long_tool_names_are_cut_with_a_hash_and_stay_unique() -> None:
    a = mcp_tool_name("server", "x" * 100 + "a")
    b = mcp_tool_name("server", "x" * 100 + "b")
    assert len(a) == len(b) == 64
    assert a != b
    assert re.fullmatch(r"[a-z][a-z0-9_]{0,63}", a)
    ToolSpec(name=a, description="")  # accepted by our own name rule


# --- the adapter ----------------------------------------------------------------------


def test_spec_uses_the_servers_input_schema(tools: dict[str, McpTool]) -> None:
    spec = tools["add"].spec()
    assert spec.name == "test__add"
    assert spec.description == "Add two integers."
    assert spec.parameters == {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    }


def test_spec_drops_schema_keyword_and_titles_and_fills_defaults() -> None:
    info = McpToolInfo.model_validate(
        {
            "name": "t",
            "inputSchema": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "title": "Args",
                "properties": {"title": {"type": "string", "title": "Title"}},
            },
        }
    )
    client = McpClient("srv", StdioTransport("unused"))
    spec = McpTool(client, info).spec()
    assert spec.description == "t from MCP server srv"
    assert spec.parameters == {"type": "object", "properties": {"title": {"type": "string"}}}


async def test_registry_runs_mcp_tool_with_unvalidated_arguments(
    tools: dict[str, McpTool],
) -> None:
    registry = ToolRegistry()
    registry.register(tools["add"])
    result = await registry.execute(ToolCall(id="1", name="test__add", arguments={"a": 4, "b": 5}))
    assert (result.output, result.is_error) == ("9", False)


async def test_is_error_result_becomes_error_tool_result(tools: dict[str, McpTool]) -> None:
    registry = ToolRegistry()
    registry.register(tools["add"])
    # Wrong argument types pass our McpArgs and are rejected by the server instead.
    call = ToolCall(id="1", name="test__add", arguments={"a": "four"})
    result = await registry.execute(call)
    assert result.is_error
    assert result.output


async def test_dead_server_becomes_error_tool_result_not_crash(tools: dict[str, McpTool]) -> None:
    registry = ToolRegistry()
    registry.register(tools["echo"])
    await tools["echo"].client.close()
    result = await registry.execute(ToolCall(id="1", name="test__echo", arguments={"text": "x"}))
    assert result.is_error
    assert result.output.startswith("MCP server test failed")


# --- connect_servers ------------------------------------------------------------------


def test_server_env_passes_only_safe_variables_and_the_config_env() -> None:
    config = McpServerConfig(name="s", command="x", env={"API_TOKEN": "given on purpose"})
    base = {"PATH": "p", "GEMINI_API_KEY": "secret", "GH_PAT": "also secret", "TEMP": "t"}
    env = server_env(config, base)
    assert env["PATH"] == "p" and env["API_TOKEN"] == "given on purpose"
    assert "GEMINI_API_KEY" not in env and "GH_PAT" not in env


async def test_connect_servers_collects_tools_and_skips_broken_ones(
    server_command: tuple[str, list[str]], tmp_path: Path
) -> None:
    command, args = server_command
    configs = [
        McpServerConfig(name="broken", command="no-such-mcp-server-xyz"),
        McpServerConfig(name="good", command=command, args=tuple(args)),
    ]
    errors: list[str] = []
    async with AsyncExitStack() as stack:
        tools = await connect_servers(
            configs, stack, on_error=lambda name, exc: errors.append(f"{name}: {exc}")
        )
        assert [t.name for t in tools] == ["good__echo", "good__add", "good__fail"]
        clients = {t.client for t in tools}
    assert errors and errors[0].startswith("broken: can't start")
    [client] = clients
    assert client.transport._proc is None  # closed by the stack
    json.dumps([t.spec().model_dump() for t in tools])  # specs are plain JSON
