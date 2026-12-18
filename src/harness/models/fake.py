"""A scripted ModelClient for tests: no network, fully deterministic."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from harness.models.base import ModelClient
from harness.types import Message, ModelResponse, ToolSpec


class FakeModelClient(ModelClient):
    """Returns scripted responses in order and records every call.

    A ``ModelResponse`` in the script is returned; an ``Exception`` is raised. Running
    past the end raises ``AssertionError`` (not a ``ModelError``, so retries can't
    swallow a test bug).
    """

    def __init__(self, responses: Sequence[ModelResponse | Exception]) -> None:
        self._script: deque[ModelResponse | Exception] = deque(responses)
        self._scripted = len(self._script)
        self._calls: list[tuple[list[Message], list[ToolSpec] | None]] = []

    @property
    def name(self) -> str:
        return "fake"

    @property
    def calls(self) -> list[tuple[list[Message], list[ToolSpec] | None]]:
        """Every ``(messages, tools)`` passed to ``generate``, copied at call time."""
        return list(self._calls)

    @property
    def remaining(self) -> int:
        """Scripted entries not yet consumed."""
        return len(self._script)

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> ModelResponse:
        self._calls.append((list(messages), list(tools) if tools is not None else None))
        if not self._script:
            raise AssertionError(
                f"FakeModelClient script exhausted: {self._scripted} response(s) scripted, "
                f"{len(self._calls)} call(s) made"
            )
        entry = self._script.popleft()
        if isinstance(entry, Exception):
            raise entry
        return entry
