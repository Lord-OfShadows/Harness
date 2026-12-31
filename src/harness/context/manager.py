"""``ContextManager``: what the loop calls to keep the history within a budget (D-66)."""

from __future__ import annotations

from harness.context.budget import clip_text
from harness.types import ToolResult

DEFAULT_MAX_OUTPUT_CHARS = 20_000


class ContextManager:
    """Shortens what goes into the history. Holds settings only, no per-run state.

    Raises:
        ValueError: if a limit is below its minimum.
    """

    def __init__(self, *, max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS) -> None:
        if max_output_chars < 200:
            raise ValueError(f"max_output_chars must be at least 200, got {max_output_chars}")
        self.max_output_chars = max_output_chars

    def clip(self, result: ToolResult) -> ToolResult:
        """``result`` with its output cut to ``max_output_chars`` (start and end kept)."""
        output = clip_text(result.output, self.max_output_chars)
        if output is result.output:
            return result
        return result.model_copy(update={"output": output})
