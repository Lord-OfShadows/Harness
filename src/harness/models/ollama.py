"""Ollama adapter: talks to a local Ollama server's ``/api/chat`` endpoint over httpx.

Plain HTTP on purpose (no ollama SDK) so you can see the exact JSON going over the wire.
"""

from __future__ import annotations

from typing import Any

import httpx

from harness.errors import ModelError
from harness.models.base import ModelClient
from harness.types import Message, ModelResponse, ToolSpec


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
        """Store configuration and create (or accept) the HTTP client.

        Args:
            host: Base URL, e.g. ``http://localhost:11434`` (strip a trailing ``/``).
            model: A model you have pulled (``ollama list``).
            http_client: Inject an ``httpx.AsyncClient`` (e.g. with ``httpx.MockTransport``)
                in tests. If ``None``, create one with ``base_url=host`` and ``timeout``;
                remember whether *you* own it so ``aclose`` only closes your own.
            timeout: Seconds per request. Local 3-4B models on a 4GB GPU can be slow,
                especially on first load.

        Raises:
            ConfigError: if ``host`` or ``model`` is empty.
        """
        raise NotImplementedError("TODO(Arjun): store config and build/accept httpx client")

    @property
    def name(self) -> str:
        """Return ``"ollama:<model>"``."""
        raise NotImplementedError("TODO(Arjun): return the client name")

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        """POST ``/api/chat`` with ``stream: false`` and translate the reply.

        Request body: ``{"model": ..., "messages": [...], "stream": false}`` plus
        ``"tools": [...]`` only when tools are given.

        Edge cases:
            - Server not running → ``httpx.ConnectError``; the message should tell the
              user to start Ollama.
            - Model not pulled → HTTP 404 with an error body.
            - Model without tool support given tools → HTTP 400 ("does not support tools").
            - Non-JSON or unexpected body shape.

        Raises:
            ModelError subclasses only (via ``_map_error``).
        """
        raise NotImplementedError("TODO(Arjun): implement Ollama generate")

    @staticmethod
    def _to_ollama_messages(messages: list[Message]) -> list[dict[str, Any]]:
        """Convert Harness messages to Ollama's chat message dicts.

        Shape: ``{"role": "system"|"user"|"assistant"|"tool", "content": str}``;
        assistant tool calls go in ``"tool_calls": [{"function": {"name", "arguments"}}]``
        with ``arguments`` as a *dict* (not a JSON string, unlike OpenAI).

        Edge cases:
            - Tool-result messages: Ollama has no call id; how will the model know which
              call a result answers when there are several?
        """
        raise NotImplementedError("TODO(Arjun): Harness messages -> Ollama messages")

    @staticmethod
    def _to_ollama_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]] | None:
        """Convert ToolSpecs to ``[{"type": "function", "function": {name, description,
        parameters}}]``. Return ``None`` when there are no tools so the key is omitted."""
        raise NotImplementedError("TODO(Arjun): ToolSpecs -> Ollama tools")

    @staticmethod
    def _from_ollama_response(body: dict[str, Any]) -> ModelResponse:
        """Convert the ``/api/chat`` JSON body into a ``ModelResponse``.

        Reads:
            - ``body["message"]["content"]`` and optional ``body["message"]["tool_calls"]``
              (generate ids yourself: Ollama does not provide them).
            - ``body["done_reason"]`` (``"stop"``, ``"length"``...) → stop reason.
            - ``body["prompt_eval_count"]`` → input tokens, ``body["eval_count"]`` →
              output tokens. Either may be **absent** (e.g. prompt cache hit).

        Raises:
            ModelError: required keys missing / wrong types.
        """
        raise NotImplementedError("TODO(Arjun): Ollama body -> ModelResponse")

    @staticmethod
    def _map_error(exc: Exception) -> ModelError:
        """Translate an httpx exception into a Harness error (returned, not raised).

        - ``httpx.TimeoutException`` → ``ModelTimeoutError``.
        - ``httpx.ConnectError`` → ``ModelTimeoutError`` (retryable, per D-3), with a
          message saying Ollama is not reachable at ``host`` and should be started.
          After the last retry, that message is what the user sees.
        - ``httpx.HTTPStatusError``: 5xx → ``ServerError``; 404 → ``InvalidRequestError``
          (model not pulled); other 4xx → ``InvalidRequestError``. Include the JSON
          ``"error"`` field from the body in the message if present.
        """
        raise NotImplementedError("TODO(Arjun): map httpx exceptions to harness errors")

    async def aclose(self) -> None:
        """Close the underlying ``httpx.AsyncClient`` if this instance created it.

        Must be safe to call twice. Leave an injected client open (the caller owns it).
        """
        raise NotImplementedError("TODO(Arjun): close the owned http client")
