"""Which MCP servers to start, read from a JSON config file (D-46).

The format is the ``mcpServers`` one used by Claude Desktop and Claude Code, so existing
server entries can be copied over::

    {
      "mcpServers": {
        "code_search": {"command": "uv", "args": ["run", "code-search"], "env": {}}
      }
    }

``allowTools`` is Harness's own addition: the server's tool names (as the server spells
them) that may run without asking, e.g. ``"allowTools": ["search_code"]`` (D-62).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from harness.errors import ConfigError

DEFAULT_MCP_CONFIG = Path.home() / ".harness" / "mcp.json"
SERVER_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")


class McpServerConfig(BaseModel):
    """How to start one server. ``name`` is the key it had under ``mcpServers``."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_by_name=True)

    name: str
    type: Literal["stdio"] = "stdio"
    command: str = Field(min_length=1)
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)
    """Extra environment variables for the server, on top of a scrubbed copy of ours."""
    allow_tools: tuple[str, ...] = Field(default=(), alias="allowTools")
    """Tools of this server that run without asking (``Verdict.ALLOW``)."""

    @field_validator("name")
    @classmethod
    def _check_name(cls, name: str) -> str:
        if not SERVER_NAME.fullmatch(name):
            raise ValueError(
                "server names must be lowercase letters, digits and underscores, starting "
                "with a letter (they become part of tool names)"
            )
        return name


def load_mcp_config(path: Path, *, required: bool = False) -> list[McpServerConfig]:
    """Read the servers listed in ``path``, in file order.

    A missing file means no servers, unless ``required`` (the user named the file).

    Raises:
        ConfigError: if the file is missing and required, isn't JSON, or an entry is
            invalid (the message names the server).
    """
    if not path.exists():
        if required:
            raise ConfigError(f"MCP config {path} does not exist")
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"can't read MCP config {path}: {exc}") from None
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        raise ConfigError(f'MCP config {path} needs an object under "mcpServers"')
    configs: list[McpServerConfig] = []
    for name, entry in servers.items():
        if not isinstance(entry, dict):
            raise ConfigError(f"MCP server {name!r} in {path}: expected an object")
        if "url" in entry:
            raise ConfigError(
                f"MCP server {name!r} in {path}: only stdio servers (command + args) are "
                "supported, not HTTP ones (url)"
            )
        try:
            configs.append(McpServerConfig(name=name, **entry))
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'entry'}: {err['msg']}"
                for err in exc.errors(include_url=False, include_input=False)
            )
            raise ConfigError(f"MCP server {name!r} in {path}: {problems}") from None
    return configs
