"""Our hand-written client against the official SDK client, on the same server: the
"then the SDK" half of M4. If these disagree, our client has a protocol bug."""

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from harness.mcp.client import McpClient
from harness.mcp.transport import StdioTransport


async def test_our_client_and_the_sdk_client_see_the_same_server(
    server_command: tuple[str, list[str]], server_env: dict[str, str]
) -> None:
    command, args = server_command

    ours = McpClient("test", StdioTransport(command, args, env=server_env))
    await ours.connect()
    our_tools = {t.name: (t.description, t.input_schema) for t in await ours.list_tools()}
    our_add = await ours.call_tool("add", {"a": 2, "b": 3})
    our_fail = await ours.call_tool("fail", {})
    await ours.close()

    params = StdioServerParameters(command=command, args=args, env=server_env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        listed = await session.list_tools()
        sdk_tools = {t.name: (t.description or "", t.input_schema) for t in listed.tools}
        sdk_add = await session.call_tool("add", {"a": 2, "b": 3})
        sdk_fail = await session.call_tool("fail", {})

    assert our_tools == sdk_tools
    assert [our_add.text] == [block.text for block in sdk_add.content]  # type: ignore[union-attr]
    assert (our_add.is_error, our_fail.is_error) == (sdk_add.is_error, sdk_fail.is_error)
    assert [our_fail.text] == [block.text for block in sdk_fail.content]  # type: ignore[union-attr]
