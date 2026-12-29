"""Tests for harness.mcp.transport."""

import sys

import pytest

from harness.errors import McpConnectionError
from harness.mcp.transport import StdioTransport
from tests.mcp.conftest import raw_server

ECHO_LINES = "import sys\nfor line in sys.stdin:\n    sys.stdout.write(line); sys.stdout.flush()"


def python(code: str, env: dict[str, str], **kwargs: float) -> StdioTransport:
    return StdioTransport(sys.executable, ["-c", code], env=env, **kwargs)


async def test_send_and_receive_one_json_line_each(server_env: dict[str, str]) -> None:
    transport = python(ECHO_LINES, server_env)
    await transport.start()
    message = {"jsonrpc": "2.0", "id": 1, "method": "x", "params": {"text": "a\nb ü"}}
    await transport.send(message)
    assert await transport.receive() == message
    await transport.close()


async def test_command_not_found_raises_connection_error(server_env: dict[str, str]) -> None:
    transport = StdioTransport("no-such-mcp-server-xyz", env=server_env)
    with pytest.raises(McpConnectionError, match="can't start"):
        await transport.start()
    await transport.close()


async def test_receive_after_server_exit_raises_connection_error(
    server_env: dict[str, str],
) -> None:
    transport = python("import sys; sys.exit(3)", server_env)
    await transport.start()
    with pytest.raises(McpConnectionError, match="exited"):
        await transport.receive()
    await transport.close()


async def test_receive_times_out_with_connection_error(server_env: dict[str, str]) -> None:
    transport = python("import time; time.sleep(30)", server_env, timeout=0.3)
    await transport.start()
    with pytest.raises(McpConnectionError, match="no answer"):
        await transport.receive()
    await transport.close()


async def test_receive_timeout_argument_overrides_default(server_env: dict[str, str]) -> None:
    transport = python("import time; time.sleep(30)", server_env, timeout=60)
    await transport.start()
    with pytest.raises(McpConnectionError, match=r"in 0\.3 s"):
        await transport.receive(timeout=0.3)
    await transport.close()


async def test_non_json_line_raises_connection_error(server_env: dict[str, str]) -> None:
    transport = python("print('Starting server...')", server_env)
    await transport.start()
    with pytest.raises(McpConnectionError, match="Starting server"):
        await transport.receive()
    await transport.close()


async def test_blank_lines_are_skipped(server_env: dict[str, str]) -> None:
    transport = python("print(); print('  '); print('{\"id\": 1}')", server_env)
    await transport.start()
    assert await transport.receive() == {"id": 1}
    await transport.close()


async def test_large_message_over_64_kib_is_received(server_env: dict[str, str]) -> None:
    transport = python(ECHO_LINES, server_env)
    await transport.start()
    big = {"text": "x" * 500_000}
    await transport.send(big)
    assert await transport.receive() == big
    await transport.close()


async def test_noisy_stderr_does_not_block_the_server(server_env: dict[str, str]) -> None:
    # ~2 MB on stderr is far more than a pipe buffer: without draining, this deadlocks.
    code = "import sys\nsys.stderr.write('noise ' * 400_000 + '\\n'); sys.stderr.flush()\n"
    code += "print('{\"done\": true}', flush=True)"
    transport = python(code, server_env, timeout=10)
    await transport.start()
    assert await transport.receive() == {"done": True}
    await transport.close()


async def test_send_after_server_exit_raises_connection_error(
    server_env: dict[str, str],
) -> None:
    transport = python("pass", server_env)
    await transport.start()
    with pytest.raises(McpConnectionError):
        await transport.receive()
    with pytest.raises(McpConnectionError):
        for _ in range(50):  # the OS may buffer the first writes
            await transport.send({"x": "y" * 10_000})
    await transport.close()


async def test_close_is_idempotent_and_safe_before_start(server_env: dict[str, str]) -> None:
    unused = python(ECHO_LINES, server_env)
    with pytest.raises(RuntimeError, match="not started"):
        await unused.receive()
    await unused.close()

    transport = python(ECHO_LINES, server_env)
    await transport.start()
    await transport.close()
    await transport.close()
    with pytest.raises(McpConnectionError, match="is closed"):
        await transport.send({"x": 1})


async def test_start_twice_is_a_bug(server_env: dict[str, str]) -> None:
    transport = python(ECHO_LINES, server_env)
    await transport.start()
    with pytest.raises(RuntimeError, match="already started"):
        await transport.start()
    await transport.close()


async def test_close_kills_a_server_that_does_not_exit(server_env: dict[str, str]) -> None:
    # Ignores EOF on stdin and keeps running.
    transport = python("import time\nwhile True: time.sleep(1)", server_env)
    await transport.start()
    proc = transport._proc
    assert proc is not None
    await transport.close()
    assert proc.returncode is not None


async def test_works_with_the_raw_server_helper(server_env: dict[str, str]) -> None:
    command, args = raw_server("send({'hello': recv()['n']})")
    transport = StdioTransport(command, args, env=server_env)
    await transport.start()
    await transport.send({"n": 7})
    assert await transport.receive() == {"hello": 7}
    await transport.close()
