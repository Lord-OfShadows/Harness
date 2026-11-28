"""A scripted ModelClient for tests: no network, fully deterministic."""

from __future__ import annotations

from collections.abc import Sequence

from harness.models.base import ModelClient
from harness.types import Message, ModelResponse, ToolSpec


class FakeModelClient(ModelClient):
    """Returns pre-scripted responses in order and records every call it receives.

    Used to test the agent loop (Milestone 2) and the retry/rate-limit wrappers without a
    real model: script "tool call, then final answer", or "429, 429, success".

    Example::

        fake = FakeModelClient([RateLimitedError("slow down"), some_response])
        # 1st generate() raises, 2nd returns some_response, 3rd raises AssertionError.
    """

    def __init__(self, responses: Sequence[ModelResponse | Exception]) -> None:
        """Store the script.

        Args:
            responses: Consumed one per ``generate`` call, in order. A ``ModelResponse``
                is returned; an ``Exception`` instance is *raised*.

        Edge cases:
            - Copy the sequence so the caller mutating their list does not change the
              script.
            - An empty script is allowed (useful to assert generate is never called).
        """
        raise NotImplementedError("TODO(Arjun): store the script and an empty call log")

    @property
    def name(self) -> str:
        """Return ``"fake"``."""
        raise NotImplementedError("TODO(Arjun): return the client name")

    @property
    def calls(self) -> list[tuple[list[Message], list[ToolSpec] | None]]:
        """Every ``(messages, tools)`` pair passed to ``generate``, in call order.

        Each recorded ``messages`` must be a *copy* taken at call time: the agent loop
        appends to its history list afterwards, and tests need to see what the model
        actually saw on each call.
        """
        raise NotImplementedError("TODO(Arjun): return the recorded calls")

    @property
    def remaining(self) -> int:
        """Number of scripted entries not yet consumed (to assert the script was used up)."""
        raise NotImplementedError("TODO(Arjun): return how many responses are left")

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        """Record the call, then return or raise the next scripted entry.

        Edge cases:
            - Record the call *before* raising a scripted exception (a retried call
              still counts as a call).
            - Script exhausted: raise ``AssertionError`` with a message saying how many
              calls were scripted vs made. Deliberately *not* a ``ModelError``, so
              retry logic can't swallow a test bug.
        """
        raise NotImplementedError("TODO(Arjun): implement scripted generate")
