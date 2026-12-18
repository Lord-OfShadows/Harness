"""Gemini adapter: translates Harness types to and from the ``google-genai`` SDK.

Privacy: free-tier requests may be used by Google to improve its products. Never send
secrets or private code through this client.
"""

from __future__ import annotations

from google import genai
from google.genai import types as gtypes

from harness.errors import ModelError
from harness.models.base import ModelClient
from harness.types import Message, ModelResponse, ToolSpec


class GeminiClient(ModelClient):
    """``ModelClient`` backed by the Gemini API (``client.aio.models.generate_content``)."""

    def __init__(self, api_key: str, model: str, *, client: genai.Client | None = None) -> None:
        """Store configuration and create (or accept) the SDK client.

        Args:
            api_key: Gemini API key. Never log it.
            model: Exact model ID (check Google AI Studio; IDs change).
            client: Inject a pre-built/mock ``genai.Client`` in tests. If ``None``,
                build one with ``genai.Client(api_key=api_key)``.

        Raises:
            ConfigError: if ``api_key`` or ``model`` is empty.
        """
        raise NotImplementedError("TODO(Arjun): store model and build/accept genai.Client")

    @property
    def name(self) -> str:
        """Return ``"gemini:<model>"``."""
        raise NotImplementedError("TODO(Arjun): return the client name")

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        """Call Gemini with the full history and translate the reply.

        Steps:
            1. Split system message(s) out of ``messages``; Gemini takes them as
               ``GenerateContentConfig(system_instruction=...)``, not as contents.
            2. Convert the rest with ``_to_gemini_contents`` and tools with
               ``_to_gemini_tools``.
            3. ``await self._client.aio.models.generate_content(...)``.
            4. Convert with ``_from_gemini_response``.
            Any SDK exception goes through ``_map_error`` and is raised as a Harness error.

        Edge cases:
            - Several system messages: concatenate, or reject? Decide and document.
            - History starting with an assistant turn or with two same-role turns in a
              row: Gemini may reject it; decide whether to merge or let it fail.
            - Disable automatic function calling: Harness runs the tools, not the SDK.

        Raises:
            ModelError subclasses only (see ``ModelClient.generate``).
        """
        raise NotImplementedError("TODO(Arjun): implement Gemini generate")

    @staticmethod
    def _to_gemini_contents(messages: list[Message]) -> list[gtypes.Content]:
        """Convert non-system Harness messages to Gemini ``Content`` objects.

        Mapping:
            - user → role ``"user"``, text ``Part``.
            - assistant → role ``"model"``; text Part and/or one
              ``Part(function_call=FunctionCall(name, args))`` per tool call.
            - tool result → role ``"user"`` with
              ``Part(function_response=FunctionResponse(name, response={...}))``.
              Gemini matches results by *function name*, so you need the name of the
              call the result answers. Where does that come from in your types?
            - Restore everything saved in ``provider_data`` (D-1). In particular, put each
              ``ToolCall``'s thought signature back on its ``function_call`` Part
              (``Part.thought_signature``). Gemini 3+ rejects the request with a 4xx if
              a function call from an earlier turn comes back without its signature.

        Edge cases:
            - Assistant message with empty text and no tool calls: skip, or send empty?
            - Several tool results in a row: Gemini prefers them in one Content.

        Raises:
            InvalidRequestError: a message cannot be represented (e.g. unknown role).
        """
        raise NotImplementedError("TODO(Arjun): Harness messages -> Gemini contents")

    @staticmethod
    def _to_gemini_tools(tools: list[ToolSpec] | None) -> list[gtypes.Tool] | None:
        """Convert ToolSpecs into one ``Tool(function_declarations=[...])``.

        Returns ``None`` (not ``[]``) when there are no tools, so the request omits the
        field entirely.

        Edge cases:
            - Gemini accepts a *subset* of JSON Schema (e.g. limited ``anyOf``,
              no ``$ref``); a Pydantic-generated schema may need cleaning in Milestone 3.
        """
        raise NotImplementedError("TODO(Arjun): ToolSpecs -> Gemini tools")

    @staticmethod
    def _from_gemini_response(response: gtypes.GenerateContentResponse) -> ModelResponse:
        """Convert a Gemini response into a Harness ``ModelResponse``.

        Reads:
            - ``response.candidates[0].content.parts``: text parts → reply text;
              ``function_call`` parts → ``ToolCall``s (generate an id if missing).
            - ``Part.thought_signature`` (bytes) → that ``ToolCall``'s ``provider_data``
              (D-1). A signature may also sit on a text part: keep it on the reply
              ``Message``'s ``provider_data`` so it is not lost either.
            - ``response.candidates[0].finish_reason`` → your stop reason.
            - ``response.usage_metadata`` (``prompt_token_count``,
              ``candidates_token_count``, ``total_token_count``) → ``Usage``.

        Edge cases:
            - No candidates (prompt blocked: see ``response.prompt_feedback``).
            - finish_reason SAFETY / MAX_TOKENS with partial or empty content.
            - ``usage_metadata`` is ``None`` or has ``None`` counts.
            - Multiple text parts: join them in order.
            - Signatures are raw ``bytes``. Pydantic's JSON output (traces, the API) tries
              to encode bytes as UTF-8 and fails on arbitrary bytes, so store them
              base64-encoded as ``str`` and decode on the way back out.

        Raises:
            ModelError: response is unusable (e.g. blocked with nothing to return).
                Decide whether a safety block is an error or a normal stop reason.
        """
        raise NotImplementedError("TODO(Arjun): Gemini response -> ModelResponse")

    @staticmethod
    def _map_error(exc: Exception) -> ModelError:
        """Translate an SDK/network exception into a Harness error (returned, not raised).

        ``google.genai.errors.APIError`` carries ``.code`` (HTTP status):
            - 429 → ``RateLimitedError`` (read retry delay from the error details if
              present). But a 429 whose message says the *daily* quota is exhausted
              should become ``QuotaExhaustedError``, since retrying it is pointless.
            - 500/502/503/504 → ``ServerError``.
            - 401/403 → ``AuthenticationError``.
            - other 4xx → ``InvalidRequestError``.
            - httpx timeouts / connection errors → ``ModelTimeoutError``.
            - anything else → plain ``ModelError``.

        Keep the original as ``__cause__`` (``raise mapped from exc`` at the call site).
        """
        raise NotImplementedError("TODO(Arjun): map SDK exceptions to harness errors")
