"""Tests for harness.models.gemini. A stand-in SDK client is injected; the real API is never
called.
"""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from google.genai import errors as gerrors
from google.genai import types as gtypes

from harness.errors import (
    AuthenticationError,
    ConfigError,
    InvalidRequestError,
    MalformedToolCallError,
    ModelError,
    ModelTimeoutError,
    QuotaExhaustedError,
    RateLimitedError,
    ServerError,
)
from harness.models import gemini
from harness.models.gemini import GENERATED_ID_KEY, SIGNATURE_KEY, GeminiClient
from harness.types import Message, ModelResponse, StopReason, ToolCall, ToolResult, ToolSpec

SIG = b"\xff\x00signature-bytes"


class StubSdk:
    """Stands in for ``genai.Client``: records requests, returns or raises a result."""

    def __init__(self, result: gtypes.GenerateContentResponse | Exception) -> None:
        self.result = result
        self.requests: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._generate))

    async def _generate(self, **kwargs: Any) -> gtypes.GenerateContentResponse:
        self.requests.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _client(result: gtypes.GenerateContentResponse | Exception | None = None) -> GeminiClient:
    sdk = StubSdk(result if result is not None else _response([gtypes.Part(text="hi")]))
    return GeminiClient("key", "gemini-test", client=cast(Any, sdk))


def _sdk(client: GeminiClient) -> StubSdk:
    return cast(StubSdk, client._client)


def _response(
    parts: list[gtypes.Part],
    finish: gtypes.FinishReason = gtypes.FinishReason.STOP,
    usage: gtypes.GenerateContentResponseUsageMetadata | None = None,
) -> gtypes.GenerateContentResponse:
    return gtypes.GenerateContentResponse(
        candidates=[
            gtypes.Candidate(
                content=gtypes.Content(role="model", parts=parts), finish_reason=finish
            )
        ],
        usage_metadata=usage,
    )


def _api_error(code: int, details: list[dict[str, Any]] | None = None) -> gerrors.APIError:
    body = {"error": {"code": code, "message": "boom", "status": "X", "details": details or []}}
    return gerrors.APIError(code, body)


def _translate(messages: list[Message]) -> tuple[str | None, list[gtypes.Content]]:
    return GeminiClient._to_gemini_contents(messages)


CALL = ToolCall(id="call-1", name="read_file", arguments={"path": "a.py"})


# --- construction ----------------------------------------------------------------


def test_gemini_requires_api_key_and_model() -> None:
    with pytest.raises(ConfigError):
        GeminiClient("", "m", client=cast(Any, StubSdk(ValueError())))
    with pytest.raises(ConfigError):
        GeminiClient("k", "", client=cast(Any, StubSdk(ValueError())))


def test_gemini_name_includes_model() -> None:
    assert _client().name == "gemini:gemini-test"


# --- request translation ---------------------------------------------------------


def test_gemini_maps_system_message_to_system_instruction() -> None:
    system, contents = _translate(
        [
            Message(role="system", content="be brief"),
            Message(role="system", content="be kind"),
            Message(role="user", content="hi"),
        ]
    )
    assert system == "be brief\n\nbe kind"
    assert [c.role for c in contents] == ["user"]


def test_gemini_rejects_request_with_only_system_messages() -> None:
    with pytest.raises(InvalidRequestError):
        _translate([Message(role="system", content="x")])


def test_gemini_maps_assistant_role_to_model() -> None:
    _, contents = _translate(
        [Message(role="user", content="hi"), Message(role="assistant", content="hello")]
    )
    assert contents[1].role == "model"
    assert contents[1].parts is not None and contents[1].parts[0].text == "hello"


def test_gemini_skips_empty_assistant_message() -> None:
    _, contents = _translate([Message(role="user", content="hi"), Message(role="assistant")])
    assert len(contents) == 1


def test_gemini_encodes_assistant_tool_call_as_function_call_part() -> None:
    _, contents = _translate(
        [Message(role="user", content="hi"), Message(role="assistant", tool_calls=(CALL,))]
    )
    parts = contents[1].parts
    assert parts is not None
    fc = parts[0].function_call
    assert fc is not None
    assert (fc.id, fc.name, fc.args) == ("call-1", "read_file", {"path": "a.py"})


def test_gemini_does_not_send_back_generated_call_ids() -> None:
    call = ToolCall(id="local", name="read_file", provider_data={GENERATED_ID_KEY: True})
    result = ToolResult(call_id="local", name="read_file", output="x")
    _, contents = _translate(
        [
            Message(role="user", content="hi"),
            Message(role="assistant", tool_calls=(call,)),
            Message.from_tool_result(result),
        ]
    )
    assert contents[1].parts is not None and contents[2].parts is not None
    fc = contents[1].parts[0].function_call
    fr = contents[2].parts[0].function_response
    assert fc is not None and fc.id is None
    assert fr is not None and fr.id is None


def test_gemini_encodes_tool_result_as_function_response_part() -> None:
    ok = ToolResult(call_id="call-1", name="read_file", output="contents")
    _, contents = _translate(
        [
            Message(role="user", content="hi"),
            Message(role="assistant", tool_calls=(CALL,)),
            Message.from_tool_result(ok),
        ]
    )
    assert contents[2].role == "user"
    assert contents[2].parts is not None
    fr = contents[2].parts[0].function_response
    assert fr is not None
    assert (fr.id, fr.name, fr.response) == ("call-1", "read_file", {"output": "contents"})


def test_gemini_encodes_error_result_under_error_key() -> None:
    failed = ToolResult(call_id="call-1", name="read_file", output="no such file", is_error=True)
    _, contents = _translate(
        [
            Message(role="user", content="hi"),
            Message(role="assistant", tool_calls=(CALL,)),
            Message.from_tool_result(failed),
        ]
    )
    assert contents[2].parts is not None
    fr = contents[2].parts[0].function_response
    assert fr is not None and fr.response == {"error": "no such file"}


def test_gemini_groups_consecutive_tool_results_into_one_turn() -> None:
    second = ToolCall(id="call-2", name="list_dir", arguments={})
    _, contents = _translate(
        [
            Message(role="user", content="hi"),
            Message(role="assistant", tool_calls=(CALL, second)),
            Message.from_tool_result(ToolResult(call_id="call-1", name="read_file", output="a")),
            Message.from_tool_result(ToolResult(call_id="call-2", name="list_dir", output="b")),
        ]
    )
    assert len(contents) == 3
    assert contents[2].parts is not None and len(contents[2].parts) == 2


async def test_gemini_omits_tools_when_none_given() -> None:
    client = _client()
    await client.generate([Message(role="user", content="hi")])
    config = _sdk(client).requests[0]["config"]
    assert config.tools is None
    assert config.automatic_function_calling.disable is True


def test_gemini_converts_tool_spec_to_function_declaration() -> None:
    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    tools = GeminiClient._to_gemini_tools(
        [ToolSpec(name="read_file", description="Read.", parameters=schema)]
    )
    assert tools is not None and tools[0].function_declarations is not None
    decl = tools[0].function_declarations[0]
    assert (decl.name, decl.description, decl.parameters_json_schema) == (
        "read_file",
        "Read.",
        schema,
    )


# --- response translation --------------------------------------------------------


def test_gemini_parses_text_response() -> None:
    resp = GeminiClient._from_gemini_response(
        _response([gtypes.Part(text="Hello, "), gtypes.Part(text="world")])
    )
    assert resp.text == "Hello, world"
    assert resp.stop_reason is StopReason.END_TURN
    assert resp.tool_calls == ()


def test_gemini_ignores_thought_parts_in_text() -> None:
    resp = GeminiClient._from_gemini_response(
        _response([gtypes.Part(text="thinking...", thought=True), gtypes.Part(text="answer")])
    )
    assert resp.text == "answer"


def test_gemini_stores_thought_signature_in_tool_call_provider_data() -> None:
    part = gtypes.Part(
        function_call=gtypes.FunctionCall(id="c1", name="read_file", args={}),
        thought_signature=SIG,
    )
    call = GeminiClient._from_gemini_response(_response([part])).tool_calls[0]
    assert call.provider_data[SIGNATURE_KEY] == base64.b64encode(SIG).decode()


def test_gemini_sends_thought_signature_back_on_function_call_part() -> None:
    part = gtypes.Part(
        function_call=gtypes.FunctionCall(id="c1", name="read_file", args={}),
        thought_signature=SIG,
    )
    reply = GeminiClient._from_gemini_response(_response([part])).message
    _, contents = _translate([Message(role="user", content="hi"), reply])
    assert contents[1].parts is not None
    assert contents[1].parts[0].thought_signature == SIG


def test_gemini_text_part_signature_round_trips() -> None:
    reply = GeminiClient._from_gemini_response(
        _response([gtypes.Part(text="done", thought_signature=SIG)])
    ).message
    _, contents = _translate([Message(role="user", content="hi"), reply])
    assert contents[1].parts is not None
    assert contents[1].parts[0].thought_signature == SIG


def test_gemini_thought_signature_survives_json_round_trip_of_message() -> None:
    part = gtypes.Part(
        function_call=gtypes.FunctionCall(id="c1", name="read_file", args={}),
        thought_signature=SIG,
    )
    reply = GeminiClient._from_gemini_response(_response([part])).message
    restored = Message.model_validate_json(reply.model_dump_json())
    _, contents = _translate([Message(role="user", content="hi"), restored])
    assert contents[1].parts is not None
    assert contents[1].parts[0].thought_signature == SIG


def test_gemini_parses_function_call_into_tool_call() -> None:
    part = gtypes.Part(
        function_call=gtypes.FunctionCall(id="c1", name="read_file", args={"path": "x.py"})
    )
    resp = GeminiClient._from_gemini_response(_response([part]))
    assert resp.stop_reason is StopReason.TOOL_CALLS
    call = resp.tool_calls[0]
    assert (call.id, call.name, dict(call.arguments)) == ("c1", "read_file", {"path": "x.py"})
    assert GENERATED_ID_KEY not in call.provider_data


def test_gemini_generates_tool_call_id_when_missing() -> None:
    parts = [
        gtypes.Part(function_call=gtypes.FunctionCall(name="read_file", args={})),
        gtypes.Part(function_call=gtypes.FunctionCall(name="read_file", args={})),
    ]
    calls = GeminiClient._from_gemini_response(_response(parts)).tool_calls
    assert calls[0].id and calls[1].id and calls[0].id != calls[1].id
    assert calls[0].provider_data[GENERATED_ID_KEY] is True


def test_gemini_reads_usage_metadata() -> None:
    meta = gtypes.GenerateContentResponseUsageMetadata(
        prompt_token_count=10, candidates_token_count=5, thoughts_token_count=3
    )
    usage = GeminiClient._from_gemini_response(_response([gtypes.Part(text="x")], usage=meta)).usage
    assert (usage.input_tokens, usage.output_tokens, usage.thinking_tokens) == (10, 5, 3)


def test_gemini_handles_missing_usage_metadata() -> None:
    usage = GeminiClient._from_gemini_response(_response([gtypes.Part(text="x")])).usage
    assert usage.total_tokens is None


def test_gemini_handles_response_with_no_candidates() -> None:
    resp = GeminiClient._from_gemini_response(gtypes.GenerateContentResponse(candidates=[]))
    assert resp.stop_reason is StopReason.BLOCKED
    assert resp.text is None and resp.tool_calls == ()


def test_gemini_handles_safety_finish_reason() -> None:
    resp = GeminiClient._from_gemini_response(
        _response([gtypes.Part(text="partial")], finish=gtypes.FinishReason.SAFETY)
    )
    assert resp.stop_reason is StopReason.BLOCKED
    assert resp.text == "partial"


@pytest.mark.parametrize(
    "reason",
    [
        gtypes.FinishReason.MALFORMED_FUNCTION_CALL,
        gtypes.FinishReason.UNEXPECTED_TOOL_CALL,
        gtypes.FinishReason.TOO_MANY_TOOL_CALLS,
    ],
)
def test_gemini_unusable_tool_call_raises_retryable_error(reason: gtypes.FinishReason) -> None:
    response = gtypes.GenerateContentResponse(
        candidates=[gtypes.Candidate(finish_reason=reason, finish_message="bad call: foo(")]
    )
    with pytest.raises(MalformedToolCallError, match="bad call: foo"):
        GeminiClient._from_gemini_response(response)


def test_gemini_missing_thought_signature_is_not_retryable() -> None:
    response = gtypes.GenerateContentResponse(
        candidates=[gtypes.Candidate(finish_reason=gtypes.FinishReason.MISSING_THOUGHT_SIGNATURE)]
    )
    with pytest.raises(InvalidRequestError, match="thought signature"):
        GeminiClient._from_gemini_response(response)


async def test_gemini_malformed_call_is_retried_by_rate_limited_client() -> None:
    from harness.models.ratelimit import RateLimitedClient
    from harness.models.retry import RetryPolicy

    malformed = gtypes.GenerateContentResponse(
        candidates=[gtypes.Candidate(finish_reason=gtypes.FinishReason.MALFORMED_FUNCTION_CALL)]
    )
    sdk = StubSdk(malformed)
    client = RateLimitedClient(
        GeminiClient("key", "m", client=cast(Any, sdk)),
        None,
        RetryPolicy(max_attempts=2),
        sleep=lambda _s: _no_sleep(),
    )
    with pytest.raises(MalformedToolCallError):
        await client.generate([Message(role="user", content="hi")])
    assert len(sdk.requests) == 2


async def _no_sleep() -> None:
    return None


def test_gemini_maps_max_tokens_finish_reason() -> None:
    resp = GeminiClient._from_gemini_response(
        _response([gtypes.Part(text="cut")], finish=gtypes.FinishReason.MAX_TOKENS)
    )
    assert resp.stop_reason is StopReason.MAX_TOKENS


async def test_gemini_generate_returns_translated_response() -> None:
    client = _client(_response([gtypes.Part(text="hello")]))
    resp = await client.generate([Message(role="user", content="hi")])
    assert isinstance(resp, ModelResponse) and resp.text == "hello"
    assert _sdk(client).requests[0]["model"] == "gemini-test"


# --- error mapping ---------------------------------------------------------------


def test_gemini_maps_429_to_rate_limited_error() -> None:
    retry = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "34s"}
    error = GeminiClient._map_error(_api_error(429, [retry]))
    assert isinstance(error, RateLimitedError)
    assert error.retry_after == 34.0


def test_gemini_maps_daily_quota_429_to_quota_exhausted() -> None:
    quota = {
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}],
    }
    assert isinstance(GeminiClient._map_error(_api_error(429, [quota])), QuotaExhaustedError)


@pytest.mark.parametrize("code", [500, 502, 503, 504])
def test_gemini_maps_5xx_to_server_error(code: int) -> None:
    assert isinstance(GeminiClient._map_error(_api_error(code)), ServerError)


@pytest.mark.parametrize("code", [401, 403])
def test_gemini_maps_401_to_authentication_error(code: int) -> None:
    assert isinstance(GeminiClient._map_error(_api_error(code)), AuthenticationError)


def test_gemini_maps_408_to_timeout_error() -> None:
    assert isinstance(GeminiClient._map_error(_api_error(408)), ModelTimeoutError)


def test_gemini_builds_sdk_client_with_request_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: seen.update(kwargs))
    GeminiClient("key", "gemini-test")
    assert seen["api_key"] == "key"
    assert seen["http_options"].timeout == 120_000


@pytest.mark.parametrize("code", [400, 404])
def test_gemini_maps_400_to_invalid_request_error(code: int) -> None:
    assert isinstance(GeminiClient._map_error(_api_error(code)), InvalidRequestError)


def test_gemini_maps_network_errors_to_timeout_error() -> None:
    request = httpx.Request("POST", "https://example.invalid")
    assert isinstance(
        GeminiClient._map_error(httpx.ConnectError("refused", request=request)),
        ModelTimeoutError,
    )
    assert isinstance(GeminiClient._map_error(TimeoutError()), ModelTimeoutError)


async def test_gemini_generate_never_leaks_sdk_exceptions() -> None:
    client = _client(_api_error(503))
    with pytest.raises(ServerError) as info:
        await client.generate([Message(role="user", content="hi")])
    assert isinstance(info.value.__cause__, gerrors.APIError)

    client = _client(RuntimeError("weird"))
    with pytest.raises(ModelError):
        await client.generate([Message(role="user", content="hi")])
