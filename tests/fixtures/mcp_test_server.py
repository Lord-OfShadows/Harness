"""A small MCP server over stdio, for tests and for looking at raw protocol messages.

Run it as a subprocess: ``python tests/fixtures/mcp_test_server.py``. It speaks
newline-delimited JSON-RPC on stdin/stdout.
"""

from mcp.server.mcpserver import MCPServer

server = MCPServer("test-server", version="1.0.0", log_level="WARNING")


@server.tool()
def echo(text: str) -> str:
    """Return the text unchanged."""
    return text


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@server.tool()
def fail(reason: str = "no reason") -> str:
    """Always fails, so clients can test tool errors."""
    raise ValueError(f"failed on purpose: {reason}")


if __name__ == "__main__":
    server.run("stdio")
