"""Ollama adapter: talks to a local Ollama server's ``/api/chat`` endpoint over httpx.

Plain HTTP on purpose (no ollama SDK) so you can see the exact JSON going over the wire.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx

from harness.errors import (
    ConfigError,
    InvalidRequestError,
    ModelError,
    ModelTimeoutError,
    ServerError,
)
from harness.models.base import ModelClient
from harness.types import (
    RAW_ARGUMENTS_KEY,
    Message,
    ModelResponse,
    StopReason,
    ToolCall,
    ToolSpec,
    Usage,
)


class OllamaClient(ModelClient):
    """``ModelClient`` backed by a local Ollama server."""

    def __init__(
        self,
        host: str,
        model: str,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 120.0,
    ) -> None:
        if not host:
            raise ConfigError("Ollama needs a host (OLLAMA_HOST)")
        if not model:
            raise ConfigError("Ollama needs a model (OLLAMA_MODEL)")
        self._host = host.rstrip("/")
        self._model = model
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(base_url=self._host, timeout=timeout)
        self._closed = False

    @property
    def name(self) -> str:
        return f"ollama:{self._model}"

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": self._to_ollama_messages(messages),
            "stream": False,
        }
        ollama_tools = self._to_ollama_tools(tools)
        if ollama_tools is not None:
            body["tools"] = ollama_tools
        try:
            response = await self._http.post("/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise self._map_error(exc, self._host) from exc
        if not isinstance(data, dict):
            raise ModelError(f"Ollama returned a non-object body: {data!r}")
        return self._from_ollama_response(data)

    @staticmethod
    def _to_ollama_messages(messages: list[Message]) -> list[dict[str, Any]]:
        """Harness messages to Ollama chat dicts. Tool results carry ``tool_name``,
        since Ollama has no call ids to match on."""
        out: list[dict[str, Any]] = []
        for message in messages:
            entry: dict[str, Any] = {"role": message.role, "content": message.content or ""}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": call.name, "arguments": dict(call.arguments)}}
                    for call in message.tool_calls
                ]
            if message.role == "tool":
                entry["tool_name"] = message.name
            out.append(entry)
        return out

    @staticmethod
    def _to_ollama_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": dict(spec.parameters),
                },
            }
            for spec in tools
        ]

    @staticmethod
    def _from_ollama_response(body: dict[str, Any]) -> ModelResponse:
        """Convert the ``/api/chat`` body to a ``ModelResponse``.

        Raises:
            ModelError: the body is missing ``message`` or has the wrong shape.
        """
        message = body.get("message")
        if not isinstance(message, dict):
            raise ModelError(f"Ollama response has no 'message' object: {body!r}")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ModelError(f"Ollama message content is not a string: {content!r}")

        calls: list[ToolCall] = []
        for raw in message.get("tool_calls") or []:
            function = raw.get("function") if isinstance(raw, dict) else None
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise ModelError(f"malformed Ollama tool call: {raw!r}")
            calls.append(
                ToolCall(
                    id=str(raw.get("id") or uuid.uuid4().hex),
                    name=function["name"],
                    arguments=_parse_arguments(function.get("arguments")),
                )
            )

        return ModelResponse(
            message=Message(role="assistant", content=content or None, tool_calls=tuple(calls)),
            stop_reason=_stop_reason(body.get("done_reason"), has_calls=bool(calls)),
            usage=Usage(
                input_tokens=_int_or_none(body.get("prompt_eval_count")),
                output_tokens=_int_or_none(body.get("eval_count")),
            ),
            raw=body,
        )

    @staticmethod
    def _map_error(exc: Exception, host: str) -> ModelError:
        """Translate an httpx exception into a Harness error (D-3)."""
        if isinstance(exc, httpx.TimeoutException):
            return ModelTimeoutError(f"Ollama at {host} timed out")
        if isinstance(exc, httpx.ConnectError):
            return ModelTimeoutError(
                f"cannot reach Ollama at {host}; is it running (ollama serve)?"
            )
        if isinstance(exc, httpx.TransportError):
            return ModelTimeoutError(f"connection to Ollama at {host} failed: {exc}")
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            detail = _error_text(exc.response)
            if status == 404:
                return InvalidRequestError(
                    f"Ollama 404: {detail} (is the model pulled? try `ollama pull <model>`)"
                )
            if status >= 500:
                return ServerError(f"Ollama {status}: {detail}")
            return InvalidRequestError(f"Ollama {status}: {detail}")
        if isinstance(exc, ValueError):
            return ModelError(f"Ollama returned invalid JSON: {exc}")
        return ModelError(f"unexpected Ollama client error: {type(exc).__name__}: {exc}")

    async def aclose(self) -> None:
        """Close the HTTP client if this instance created it. Safe to call twice."""
        if self._owns_client and not self._closed:
            await self._http.aclose()
        self._closed = True


def _stop_reason(reason: Any, *, has_calls: bool) -> StopReason:
    if reason == "length":
        return StopReason.MAX_TOKENS
    if has_calls:
        return StopReason.TOOL_CALLS
    if reason in ("stop", None):
        return StopReason.END_TURN
    return StopReason.OTHER


def _parse_arguments(value: Any) -> dict[str, Any]:
    """Ollama sends arguments as an object; accept a JSON string too. Anything else
    is kept under ``RAW_ARGUMENTS_KEY`` so validation reports it (D-12)."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
    return {RAW_ARGUMENTS_KEY: str(value)}


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text or response.reason_phrase
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, str):
        return error
    return response.text
