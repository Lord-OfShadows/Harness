"""The ModelClient interface every provider adapter implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

from harness.types import Message, ModelResponse, ToolSpec


class ModelClient(ABC):
    """Provider-neutral interface to a chat model."""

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
        """Send the conversation to the model and return its next reply."""

    async def aclose(self) -> None:  # noqa: B027 (optional hook, not abstract)
        """Release resources such as HTTP connections. Default: nothing to release."""
