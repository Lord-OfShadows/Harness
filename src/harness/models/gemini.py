"""Gemini adapter: translates Harness types to and from the ``google-genai`` SDK.

Privacy: free-tier requests may be used by Google to improve its products. Never send
secrets or private code through this client.
"""

from __future__ import annotations

import asyncio
import base64
import re
import uuid
from typing import Any

import httpx
from google import genai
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
from harness.models.base import ModelClient
from harness.types import (
    Message,
    ModelResponse,
    StopReason,
    ToolCall,
    ToolSpec,
    Usage,
)

# Keys this adapter uses in provider_data (D-1). Nothing outside this module reads them.
SIGNATURE_KEY = "gemini_thought_signature"
"""Base64 thought signature of a function-call part (on ToolCall) or text part (on
Message)."""
REQUEST_TIMEOUT_MS = 120_000
"""Per-request timeout. The SDK default can wait far longer on a stuck connection."""

GENERATED_ID_KEY = "gemini_generated_id"
"""True when Gemini gave no call id and we generated one, so it is not sent back."""

_RETRY_REASONS = {
    gtypes.FinishReason.MALFORMED_FUNCTION_CALL,
    gtypes.FinishReason.UNEXPECTED_TOOL_CALL,
    gtypes.FinishReason.TOO_MANY_TOOL_CALLS,
}
"""The model's tool call was unusable; resampling usually fixes it (D-19)."""

_BLOCKED_REASONS = {
    gtypes.FinishReason.SAFETY,
    gtypes.FinishReason.RECITATION,
    gtypes.FinishReason.BLOCKLIST,
    gtypes.FinishReason.PROHIBITED_CONTENT,
    gtypes.FinishReason.SPII,
    gtypes.FinishReason.IMAGE_SAFETY,
    gtypes.FinishReason.IMAGE_PROHIBITED_CONTENT,
    gtypes.FinishReason.MODEL_ARMOR,
}


class GeminiClient(ModelClient):
    """``ModelClient`` backed by the Gemini API."""

    def __init__(self, api_key: str, model: str, *, client: genai.Client | None = None) -> None:
        if not api_key:
            raise ConfigError("Gemini needs an API key (GEMINI_API_KEY)")
        if not model:
            raise ConfigError("Gemini needs a model ID (GEMINI_MODEL)")
        self._model = model
        self._client = (
            client
            if client is not None
            else genai.Client(
                api_key=api_key, http_options=gtypes.HttpOptions(timeout=REQUEST_TIMEOUT_MS)
            )
        )

    @property
    def name(self) -> str:
        return f"gemini:{self._model}"

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        system, contents = self._to_gemini_contents(messages)
        config = gtypes.GenerateContentConfig(
            system_instruction=system,
            tools=self._to_gemini_tools(tools),
            # Harness runs the tools itself; the SDK must never call them.
            automatic_function_calling=gtypes.AutomaticFunctionCallingConfig(disable=True),
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model, contents=contents, config=config
            )
        except Exception as exc:
            raise self._map_error(exc) from exc
        return self._from_gemini_response(response)

    @staticmethod
    def _to_gemini_contents(
        messages: list[Message],
    ) -> tuple[str | None, list[gtypes.Content]]:
        """Split out the system prompt and convert the rest to Gemini ``Content``s.

        - Several system messages are joined with blank lines (D-19).
        - Consecutive tool messages become one ``user`` turn, as Gemini expects all
          results of one reply together.
        - An assistant message with no text and no tool calls is skipped: Gemini rejects
          a turn with no parts.

        Raises:
            InvalidRequestError: nothing left to send after removing system messages.
        """
        system_parts: list[str] = []
        contents: list[gtypes.Content] = []
        calls_by_id: dict[str, ToolCall] = {}

        for message in messages:
            if message.role == "system":
                system_parts.append(message.content or "")
            elif message.role == "user":
                contents.append(
                    gtypes.Content(role="user", parts=[gtypes.Part(text=message.content)])
                )
            elif message.role == "assistant":
                parts = _assistant_parts(message)
                for call in message.tool_calls:
                    calls_by_id[call.id] = call
                if parts:
                    contents.append(gtypes.Content(role="model", parts=parts))
            else:
                part = _function_response_part(message, calls_by_id)
                previous = contents[-1] if contents else None
                if previous is not None and _is_function_response_turn(previous):
                    assert previous.parts is not None
                    previous.parts.append(part)
                else:
                    contents.append(gtypes.Content(role="user", parts=[part]))

        if not contents:
            raise InvalidRequestError("no messages to send besides the system prompt")
        system = "\n\n".join(system_parts) if system_parts else None
        return system, contents

    @staticmethod
    def _to_gemini_tools(tools: list[ToolSpec] | None) -> list[gtypes.Tool] | None:
        """One ``Tool`` holding every declaration, or ``None`` when there are no tools.

        Uses ``parameters_json_schema``, which takes full JSON Schema (including
        ``additionalProperties``), rather than Gemini's own restricted ``Schema`` type.
        """
        if not tools:
            return None
        declarations = [
            gtypes.FunctionDeclaration(
                name=spec.name,
                description=spec.description,
                parameters_json_schema=dict(spec.parameters),
            )
            for spec in tools
        ]
        return [gtypes.Tool(function_declarations=declarations)]

    @staticmethod
    def _from_gemini_response(response: gtypes.GenerateContentResponse) -> ModelResponse:
        """Convert a Gemini response to a ``ModelResponse``.

        A blocked prompt (no candidates) or a safety stop is not an error: it returns an
        empty or partial assistant message with ``StopReason.BLOCKED`` (D-19).

        Raises:
            MalformedToolCallError: the model produced an unusable tool call (retryable).
            InvalidRequestError: Gemini says a thought signature is missing, which is a
                bug in this adapter, so retrying cannot help.
        """
        usage = _usage(response.usage_metadata)
        if not response.candidates:
            return ModelResponse(
                message=Message(role="assistant"),
                stop_reason=StopReason.BLOCKED,
                usage=usage,
                raw=response,
            )

        candidate = response.candidates[0]
        reason = candidate.finish_reason
        detail = f"Gemini finish_reason {reason.name if reason else None}: " + (
            candidate.finish_message or "no details"
        )
        if reason in _RETRY_REASONS:
            raise MalformedToolCallError(detail)
        if reason == gtypes.FinishReason.MISSING_THOUGHT_SIGNATURE:
            raise InvalidRequestError(detail + " (a thought signature was not sent back)")
        parts = candidate.content.parts if candidate.content and candidate.content.parts else []
        texts: list[str] = []
        calls: list[ToolCall] = []
        text_signature: str | None = None

        for part in parts:
            if part.function_call is not None:
                calls.append(_tool_call(part))
            elif part.text is not None and not part.thought:
                texts.append(part.text)
                if part.thought_signature and text_signature is None:
                    text_signature = _encode(part.thought_signature)

        message = Message(
            role="assistant",
            content="".join(texts) or None,
            tool_calls=tuple(calls),
            provider_data={SIGNATURE_KEY: text_signature} if text_signature else {},
        )
        return ModelResponse(
            message=message,
            stop_reason=_stop_reason(candidate.finish_reason, has_calls=bool(calls)),
            usage=usage,
            raw=response,
        )

    @staticmethod
    def _map_error(exc: Exception) -> ModelError:
        """Translate an SDK or network exception into a Harness error (D-3). 408 is a
        server-side timeout, so it is retryable like a network timeout."""
        if isinstance(exc, gerrors.APIError):
            message = f"Gemini API error {exc.code}: {exc.message or exc.status or ''}".strip()
            code = exc.code
            if code == 429:
                details = _error_details(exc)
                if _is_daily_quota(details):
                    return QuotaExhaustedError(message)
                return RateLimitedError(message, retry_after=_retry_delay(details))
            if code == 408:
                return ModelTimeoutError(message)
            if code in (401, 403):
                return AuthenticationError(message)
            if 400 <= code < 500:
                return InvalidRequestError(message)
            if code >= 500:
                return ServerError(message)
            return ModelError(message)
        if isinstance(exc, (httpx.TransportError, asyncio.TimeoutError, TimeoutError)):
            return ModelTimeoutError(f"could not reach Gemini: {type(exc).__name__}: {exc}")
        return ModelError(f"unexpected Gemini client error: {type(exc).__name__}: {exc}")


def _assistant_parts(message: Message) -> list[gtypes.Part]:
    parts: list[gtypes.Part] = []
    if message.content:
        signature = message.provider_data.get(SIGNATURE_KEY)
        parts.append(gtypes.Part(text=message.content, thought_signature=_decode(signature)))
    for call in message.tool_calls:
        parts.append(
            gtypes.Part(
                function_call=gtypes.FunctionCall(
                    id=None if call.provider_data.get(GENERATED_ID_KEY) else call.id,
                    name=call.name,
                    args=dict(call.arguments),
                ),
                thought_signature=_decode(call.provider_data.get(SIGNATURE_KEY)),
            )
        )
    return parts


def _function_response_part(message: Message, calls_by_id: dict[str, ToolCall]) -> gtypes.Part:
    assert message.name is not None and message.tool_call_id is not None
    call = calls_by_id.get(message.tool_call_id)
    send_id = call is not None and not call.provider_data.get(GENERATED_ID_KEY)
    key = "error" if message.is_error else "output"
    return gtypes.Part(
        function_response=gtypes.FunctionResponse(
            id=message.tool_call_id if send_id else None,
            name=message.name,
            response={key: message.content or ""},
        )
    )


def _is_function_response_turn(content: gtypes.Content) -> bool:
    return (
        content.role == "user"
        and bool(content.parts)
        and all(p.function_response is not None for p in content.parts or [])
    )


def _tool_call(part: gtypes.Part) -> ToolCall:
    fc = part.function_call
    assert fc is not None
    provider_data: dict[str, Any] = {}
    if part.thought_signature:
        provider_data[SIGNATURE_KEY] = _encode(part.thought_signature)
    call_id = fc.id
    if not call_id:
        call_id = uuid.uuid4().hex
        provider_data[GENERATED_ID_KEY] = True
    return ToolCall(
        id=call_id,
        name=fc.name or "",
        arguments=fc.args or {},
        provider_data=provider_data,
    )


def _stop_reason(reason: gtypes.FinishReason | None, *, has_calls: bool) -> StopReason:
    if reason in _BLOCKED_REASONS:
        return StopReason.BLOCKED
    if reason == gtypes.FinishReason.MAX_TOKENS:
        return StopReason.MAX_TOKENS
    if has_calls:
        return StopReason.TOOL_CALLS
    if reason in (None, gtypes.FinishReason.STOP):
        return StopReason.END_TURN
    return StopReason.OTHER


def _usage(meta: gtypes.GenerateContentResponseUsageMetadata | None) -> Usage:
    if meta is None:
        return Usage()
    return Usage(
        input_tokens=meta.prompt_token_count,
        output_tokens=meta.candidates_token_count,
        thinking_tokens=meta.thoughts_token_count,
    )


def _encode(signature: bytes) -> str:
    return base64.b64encode(signature).decode("ascii")


def _decode(signature: Any) -> bytes | None:
    return base64.b64decode(signature) if isinstance(signature, str) else None


def _error_details(exc: gerrors.APIError) -> list[dict[str, Any]]:
    body = exc.details if isinstance(exc.details, dict) else {}
    error = body.get("error", body)
    details = error.get("details") if isinstance(error, dict) else None
    return [d for d in details if isinstance(d, dict)] if isinstance(details, list) else []


def _is_daily_quota(details: list[dict[str, Any]]) -> bool:
    """True if a ``QuotaFailure`` names a per-day quota (retrying today is pointless)."""
    for detail in details:
        for violation in detail.get("violations", []) or []:
            if isinstance(violation, dict) and "PerDay" in str(violation.get("quotaId", "")):
                return True
    return False


_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)s\s*$")


def _retry_delay(details: list[dict[str, Any]]) -> float | None:
    """Seconds from a ``RetryInfo`` detail (``"retryDelay": "34s"``), if present."""
    for detail in details:
        delay = detail.get("retryDelay")
        if isinstance(delay, str) and (match := _DURATION.match(delay)):
            return float(match.group(1))
    return None
