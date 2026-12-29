"""Tests for harness.mcp.config."""

import json
from pathlib import Path

import pytest

from harness.errors import ConfigError
from harness.mcp.config import McpServerConfig, load_mcp_config


def write(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_reads_servers_in_file_order(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        {
            "mcpServers": {
                "search": {"command": "uv", "args": ["run", "search"], "env": {"K": "v"}},
                "files": {"type": "stdio", "command": "npx"},
            }
        },
    )
    assert load_mcp_config(path) == [
        McpServerConfig(name="search", command="uv", args=("run", "search"), env={"K": "v"}),
        McpServerConfig(name="files", command="npx"),
    ]


def test_reads_allow_tools(tmp_path: Path) -> None:
    path = write(
        tmp_path, {"mcpServers": {"code": {"command": "x", "allowTools": ["search_code"]}}}
    )
    assert load_mcp_config(path)[0].allow_tools == ("search_code",)


def test_missing_file_means_no_servers_unless_required(tmp_path: Path) -> None:
    assert load_mcp_config(tmp_path / "none.json") == []
    with pytest.raises(ConfigError, match="does not exist"):
        load_mcp_config(tmp_path / "none.json", required=True)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "can't read"),
        ("[]", "mcpServers"),
        ('{"servers": {}}', "mcpServers"),
        ('{"mcpServers": {"a": "npx"}}', "expected an object"),
        ('{"mcpServers": {"a": {"url": "https://x"}}}', "only stdio"),
        ('{"mcpServers": {"a": {"args": []}}}', "command: Field required"),
        ('{"mcpServers": {"a": {"command": "x", "cwd": "/"}}}', "cwd: Extra inputs"),
        ('{"mcpServers": {"a": {"command": "x", "type": "http"}}}', "type:"),
        ('{"mcpServers": {"Bad-Name": {"command": "x"}}}', "server names must be"),
        ('{"mcpServers": {"a": {"command": "x", "allowTools": "s"}}}', "allowTools"),
    ],
)
def test_invalid_config_names_the_problem(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "mcp.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_mcp_config(path)
