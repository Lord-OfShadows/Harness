"""The ModelClient interface every provider adapter implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

from harness.types import Message, ModelResponse, ToolSpec


class ModelClient(ABC):
    """Provider-neutral interface to a chat model.

    Contract every implementation must keep:
        - **Stateless.** ``generate`` receives the *entire* history every call and keeps
          no conversation state of its own. Caller owns the history.
        - **Harness types only.** Takes and returns ``harness.types``; provider SDK types
          never leak out of the adapter.
        - **Harness errors only.** Every failure is raised as a ``harness.errors``
          subclass (e.g. a 429 becomes ``RateLimitedError``), never a raw SDK/httpx
          exception, so ``retry.py`` can decide by type.
        - **Usage reported.** The response carries the call's ``Usage`` (or your chosen
          "unknown" representation) so the rate limiter can count tokens.
        - **No retries inside adapters.** Retry and rate limiting are layered on top by
          ``RateLimitedClient``, so they are written once and tested once.

    ABC rather than ``typing.Protocol``: a subclass that forgets ``generate`` fails at
    instantiation, not at first call. (Worth a DECISIONS.md entry.)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for logs/traces, e.g. ``"gemini:<model-id>"``."""

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        """Send the conversation to the model and return its next reply.

        Args:
            messages: Full conversation history, oldest first. Must not be mutated.
            tools: Tools the model may call this turn. ``None`` or ``[]`` means no tools.

        Returns:
            The model's reply: text and/or tool calls, plus usage.

        Raises:
            RetryableModelError: transient failure (429, 5xx, timeout).
            AuthenticationError: bad/missing credentials.
            InvalidRequestError: the request itself is malformed or unsupported.
            QuotaExhaustedError: daily quota is used up.
        """

    async def aclose(self) -> None:  # noqa: B027 (optional hook, not abstract)
        """Release resources such as HTTP connections. Default: nothing to release."""
