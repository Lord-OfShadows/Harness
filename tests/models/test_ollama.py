"""Tests for harness.models.ollama. Use httpx.MockTransport; never need Ollama running."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from harness.errors import (
    ConfigError,
    InvalidRequestError,
    ModelError,
    ModelTimeoutError,
    ServerError,
)
from harness.models.ollama import OllamaClient
from harness.types import (
    RAW_ARGUMENTS_KEY,
    Message,
    StopReason,
    ToolCall,
    ToolResult,
    ToolSpec,
)

HOST = "http://ollama.test"
USER = [Message(role="user", content="hi")]
OK_BODY: dict[str, Any] = {
    "message": {"role": "assistant", "content": "hello"},
    "done_reason": "stop",
    "prompt_eval_count": 12,
    "eval_count": 4,
}

Handler = Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler) -> tuple[OllamaClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    http = httpx.AsyncClient(base_url=HOST, transport=httpx.MockTransport(record))
    return OllamaClient(HOST, "llama-test", http_client=http), seen


def _json(body: Any, status: int = 200) -> Handler:
    return lambda _request: httpx.Response(status, json=body)


def _raises(exc: Exception) -> Handler:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise exc

    return handler


def test_ollama_requires_host_and_model() -> None:
    with pytest.raises(ConfigError):
        OllamaClient("", "m")
    with pytest.raises(ConfigError):
        OllamaClient(HOST, "")


def test_ollama_name_includes_model() -> None:
    assert OllamaClient(HOST + "/", "llama-test").name == "ollama:llama-test"


# --- request translation ---------------------------------------------------------


async def test_ollama_posts_to_api_chat_with_stream_false() -> None:
    client, seen = _client(_json(OK_BODY))
    await client.generate(USER)
    request = seen[0]
    assert request.method == "POST"
    assert request.url.path == "/api/chat"
    body = json.loads(request.content)
    assert body["stream"] is False
    assert body["model"] == "llama-test"
    assert body["messages"] == [{"role": "user", "content": "hi"}]


def test_ollama_converts_messages_with_roles() -> None:
    call = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    converted = OllamaClient._to_ollama_messages(
        [
            Message(role="system", content="sys"),
            Message(role="user", content="hi"),
            Message(role="assistant", content="checking", tool_calls=(call,)),
            Message.from_tool_result(ToolResult(call_id="c1", name="read_file", output="x")),
        ]
    )
    assert [m["role"] for m in converted] == ["system", "user", "assistant", "tool"]
    assert converted[3] == {"role": "tool", "content": "x", "tool_name": "read_file"}


def test_ollama_encodes_tool_call_arguments_as_dict() -> None:
    call = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    converted = OllamaClient._to_ollama_messages([Message(role="assistant", tool_calls=(call,))])
    assert converted[0]["tool_calls"] == [
        {"function": {"name": "read_file", "arguments": {"path": "a.py"}}}
    ]


async def test_ollama_omits_tools_key_when_no_tools() -> None:
    client, seen = _client(_json(OK_BODY))
    await client.generate(USER)
    await client.generate(USER, [ToolSpec(name="read_file", description="Read.")])
    assert "tools" not in json.loads(seen[0].content)
    tools = json.loads(seen[1].content)["tools"]
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "read_file"


# --- response translation --------------------------------------------------------


def test_ollama_parses_text_response() -> None:
    resp = OllamaClient._from_ollama_response(OK_BODY)
    assert resp.text == "hello"
    assert resp.stop_reason is StopReason.END_TURN
    assert resp.tool_calls == ()


def test_ollama_parses_tool_calls_and_generates_ids() -> None:
    body = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"path": "a.py"}}},
                {"function": {"name": "read_file", "arguments": '{"path": "b.py"}'}},
            ],
        },
        "done_reason": "stop",
    }
    resp = OllamaClient._from_ollama_response(body)
    assert resp.stop_reason is StopReason.TOOL_CALLS
    first, second = resp.tool_calls
    assert first.id and second.id and first.id != second.id
    assert dict(first.arguments) == {"path": "a.py"}
    assert dict(second.arguments) == {"path": "b.py"}
    assert resp.text is None


def test_ollama_keeps_unparseable_arguments_under_raw_key() -> None:
    body = {
        "message": {
            "role": "assistant",
            "tool_calls": [{"function": {"name": "read_file", "arguments": "{not json"}}],
        }
    }
    call = OllamaClient._from_ollama_response(body).tool_calls[0]
    assert dict(call.arguments) == {RAW_ARGUMENTS_KEY: "{not json"}


def test_ollama_reads_prompt_eval_count_and_eval_count_as_usage() -> None:
    usage = OllamaClient._from_ollama_response(OK_BODY).usage
    assert (usage.input_tokens, usage.output_tokens) == (12, 4)


def test_ollama_handles_missing_token_counts() -> None:
    body = {"message": {"role": "assistant", "content": "x"}, "done_reason": "stop"}
    usage = OllamaClient._from_ollama_response(body).usage
    assert usage.input_tokens is None and usage.output_tokens is None


def test_ollama_maps_length_to_max_tokens() -> None:
    body = {"message": {"role": "assistant", "content": "cut"}, "done_reason": "length"}
    assert OllamaClient._from_ollama_response(body).stop_reason is StopReason.MAX_TOKENS


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": "not an object"},
        {"message": {"content": 5}},
        {"message": {"tool_calls": [{"function": {"arguments": {}}}]}},
    ],
)
def test_ollama_raises_model_error_on_malformed_body(body: dict[str, Any]) -> None:
    with pytest.raises(ModelError):
        OllamaClient._from_ollama_response(body)


async def test_ollama_raises_model_error_on_non_json_body() -> None:
    client, _ = _client(lambda _r: httpx.Response(200, text="<html>"))
    with pytest.raises(ModelError):
        await client.generate(USER)


# --- error mapping ---------------------------------------------------------------


async def test_ollama_connection_refused_raises_retryable_error_naming_host() -> None:
    client, _ = _client(_raises(httpx.ConnectError("refused")))
    with pytest.raises(ModelTimeoutError, match=r"ollama\.test"):
        await client.generate(USER)


async def test_ollama_timeout_raises_model_timeout_error() -> None:
    client, _ = _client(_raises(httpx.ReadTimeout("slow")))
    with pytest.raises(ModelTimeoutError):
        await client.generate(USER)


async def test_ollama_404_model_not_pulled_raises_invalid_request() -> None:
    client, _ = _client(_json({"error": "model 'llama-test' not found"}, status=404))
    with pytest.raises(InvalidRequestError, match="not found"):
        await client.generate(USER)


async def test_ollama_400_raises_invalid_request() -> None:
    client, _ = _client(_json({"error": "does not support tools"}, status=400))
    with pytest.raises(InvalidRequestError, match="does not support tools"):
        await client.generate(USER)


async def test_ollama_5xx_raises_server_error() -> None:
    client, _ = _client(_json({"error": "boom"}, status=500))
    with pytest.raises(ServerError):
        await client.generate(USER)


# --- lifecycle -------------------------------------------------------------------


async def test_ollama_aclose_closes_owned_client_only() -> None:
    injected = httpx.AsyncClient(transport=httpx.MockTransport(_json(OK_BODY)))
    await OllamaClient(HOST, "m", http_client=injected).aclose()
    assert not injected.is_closed

    owned = OllamaClient(HOST, "m")
    await owned.aclose()
    assert owned._http.is_closed


async def test_ollama_aclose_is_idempotent() -> None:
    client = OllamaClient(HOST, "m")
    await client.aclose()
    await client.aclose()
