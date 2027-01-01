# MCP over stdio: what's on the wire

Notes from talking to an MCP server by hand (2026-12-29), before writing the client. The server is `tests/fixtures/mcp_test_server.py`, built with the official SDK (`mcp` 2.4.1), so the messages are what a real server sends.

## Transport

- The client starts the server as a **subprocess** and talks over its **stdin/stdout**.
- Each message is **one line of JSON** (newline-delimited; a message never contains a raw newline).
- **stdout carries only protocol messages.** The server writes logs and tracebacks to **stderr**. The client must keep reading stderr (or send it somewhere), or the pipe buffer fills and the server blocks forever.
- Closing the server's stdin tells it to shut down; it then exits on its own (exit code 0 here).

## JSON-RPC 2.0 in four shapes

| Shape | Has `id`? | Has `method`? | Example |
|---|---|---|---|
| Request | yes | yes | `{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}` |
| Response (success) | yes (same id) | no | `{"jsonrpc": "2.0", "id": 2, "result": {...}}` |
| Response (error) | yes (same id) | no | `{"jsonrpc": "2.0", "id": 6, "error": {"code": -32601, "message": "Method not found"}}` |
| Notification | **no** | yes | `{"jsonrpc": "2.0", "method": "notifications/initialized"}`: no reply ever comes |

The client matches each response to its request **by `id`**. The server may also send its own notifications (e.g. log messages) or requests (e.g. `ping`) at any time, interleaved with responses.

## The session

**1. `initialize`** (client → server, request). The client proposes a protocol version and says who it is:

```json
>>> {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2026-07-28", "capabilities": {}, "clientInfo": {"name": "harness", "version": "0.1"}}}
<<< {"jsonrpc": "2.0", "id": 1, "result": {"capabilities": {"prompts": {"listChanged": false}, "resources": {"listChanged": false, "subscribe": false}, "tools": {"listChanged": false}}, "protocolVersion": "2025-11-25", "serverInfo": {"name": "test-server", "version": "1.0.0"}}}
```

We asked for `2026-07-28`; the server answered `2025-11-25`, the version it will speak. **Version negotiation:** the client either supports the server's version or disconnects. The `capabilities` say what the server offers (`tools`, `resources`, `prompts`).

**2. `notifications/initialized`** (client → server, notification). Required before anything else; no reply.

**3. `tools/list`**: the server's tools, each with a `name`, a `description` and an `inputSchema` (JSON Schema, the same idea as our `ToolSpec.parameters`):

```json
{"name": "add", "description": "Add two integers.",
 "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
 "outputSchema": {...}}
```

**4. `tools/call`**: the result's `content` is a **list of blocks** (`text`, and also `image`, `audio`, `resource`, ...), not a single string:

```json
>>> {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "add", "arguments": {"a": 2, "b": 3}}}
<<< {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "5"}], "isError": false, "structuredContent": {"result": 5}}}
```

## Two kinds of failure

| What went wrong | How it arrives | Example |
|---|---|---|
| The **tool** failed (bad input, exception, unknown tool name) | a normal `result` with `"isError": true` | `{"result": {"content": [{"type": "text", "text": "Error executing tool fail"}], "isError": true}}` |
| The **protocol** failed (unknown method, malformed request) | a JSON-RPC `error` object | `{"error": {"code": -32601, "message": "Method not found", "data": "no/such/method"}}` |

This maps straight onto Harness: a tool failure becomes an error `ToolResult` the model sees (D-8); a protocol error is a bug or a broken server, so it's an exception.

Note what the model would see for `fail`: only "Error executing tool fail". The real reason (`failed on purpose: demo`) went to the server's stderr.

## Our client vs the SDK's client

`tests/mcp/test_sdk_comparison.py` runs the same server through our `McpClient` and the SDK's `ClientSession` and checks they see the same tools and results. Where the two differ:

| | Harness | `mcp` SDK |
|---|---|---|
| Concurrency | one request at a time, the reply read inline | a background reader task routes replies to waiting requests by id, so many can be in flight |
| Server environment | only a short list of safe variables (`HOME`, `PATH`, temp folders, ...) plus the config's `env`; was a denylist until D-79 | the same idea: an allowlist plus the config's `env` |
| Shutdown | close stdin, wait, then kill the whole process tree (`taskkill /T` on Windows, the process group elsewhere); only the direct child until D-80 | close stdin, wait, then kill the whole process tree (a job object on Windows) |
| Server requests (`sampling`, `roots`, `elicitation`) | `ping` is answered; anything else gets `-32601` | handlers can be registered for each |
| Startup | `initialize` gets a longer timeout (D-49) | no timeout unless the caller sets one |

The two that mattered most: the allowlist is safer (a new secret named, say, `GH_PAT` slipped through our old denylist), and killing only the direct child leaks processes when the server is a wrapper like `npx` or `uvx`. Both were fixed before M10, where tools run on a public server (D-79, D-80).

## Trying a real server

`uvx mcp-server-time` (the reference time server) works unchanged:

```json
{"mcpServers": {"time": {"command": "uvx", "args": ["mcp-server-time", "--local-timezone=Asia/Kolkata"]}}}
```

`uv run harness mcp --mcp-config mcp.json` lists `time__get_current_time`, `time__convert_time` and `time__get_time_ago`. A live run ("What time is it in Tokyo, and how far ahead of India is it?") used two of them and answered in 3 steps. The reference filesystem server (`npx @modelcontextprotocol/server-filesystem`) failed on 2026-12-29 with `ERR_MODULE_NOT_FOUND` from the npm package itself; Harness reported it as unavailable and carried on.

Harness asks before every MCP tool call. To let a read-only tool run without asking, list it (by the server's own name for it) under `allowTools`, a Harness-only key (D-62):

```json
{"mcpServers": {"code": {"command": "uv", "args": ["run", "harness-code-search", "serve", "--repo", "../gfs"], "allowTools": ["search_code"]}}}
```
