"""``ContextManager``: what the loop calls to keep the history within a budget (D-66 to D-68)."""

from __future__ import annotations

import logging

from harness.context.budget import clip_text, estimate_history, estimate_message
from harness.context.compact import Compaction, compact
from harness.models.base import ModelClient
from harness.types import Message, ToolResult

log = logging.getLogger(__name__)

DEFAULT_MAX_OUTPUT_CHARS = 20_000
DEFAULT_BUDGET_TOKENS = 50_000
DEFAULT_KEEP_RECENT_TURNS = 3
TRIMMED_PREFIX = "[output of "


class ContextManager:
    """Shortens what goes into the history. Holds settings only, no per-run state.

    - ``clip``: a result's output is cut to ``max_output_chars`` as it enters the history.
    - ``trim``: past ``budget_tokens``, outputs of old tool calls become a one-line note,
      oldest first; the last ``keep_recent_turns`` model turns are never touched.
    - ``compact``: if trimming wasn't enough, everything between the task and the recent
      turns is summarised by the model into the task message.

    Raises:
        ValueError: if a limit is below its minimum.
    """

    def __init__(
        self,
        *,
        budget_tokens: int = DEFAULT_BUDGET_TOKENS,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
    ) -> None:
        if budget_tokens < 1_000:
            raise ValueError(f"budget_tokens must be at least 1000, got {budget_tokens}")
        if max_output_chars < 200:
            raise ValueError(f"max_output_chars must be at least 200, got {max_output_chars}")
        if keep_recent_turns < 1:
            raise ValueError(f"keep_recent_turns must be at least 1, got {keep_recent_turns}")
        self.budget_tokens = budget_tokens
        self.max_output_chars = max_output_chars
        self.keep_recent_turns = keep_recent_turns

    def clip(self, result: ToolResult) -> ToolResult:
        """``result`` with its output cut to ``max_output_chars`` (start and end kept)."""
        output = clip_text(result.output, self.max_output_chars)
        if output is result.output:
            return result
        return result.model_copy(update={"output": output})

    def over_budget(self, history: list[Message]) -> bool:
        return estimate_history(history) > self.budget_tokens

    def recent_start(self, history: list[Message]) -> int:
        """Index of the first message of the last ``keep_recent_turns`` assistant turns
        (2, right after the system prompt and task, if there are fewer turns)."""
        turns = [i for i, message in enumerate(history) if message.role == "assistant"]
        if len(turns) < self.keep_recent_turns:
            return min(2, len(history))
        return max(2, turns[-self.keep_recent_turns])

    def trim(self, history: list[Message]) -> list[Message]:
        """``history`` with old tool outputs replaced by a note until it fits the budget.

        Returns the same list if nothing had to change. Every tool message stays (the
        model API needs a result for each call); only its content shrinks.
        """
        tokens = estimate_history(history)
        if tokens <= self.budget_tokens:
            return history
        trimmed = list(history)
        for i in range(2, self.recent_start(history)):
            message = trimmed[i]
            content = message.content or ""
            if message.role != "tool" or content.startswith(TRIMMED_PREFIX):
                continue
            note = (
                f"{TRIMMED_PREFIX}{message.name} removed to save context ({len(content):,} "
                "characters); call the tool again if you need it]"
            )
            if len(note) >= len(content):
                continue
            shorter = message.model_copy(update={"content": note})
            tokens += estimate_message(shorter) - estimate_message(message)
            trimmed[i] = shorter
            if tokens <= self.budget_tokens:
                break
        log.info("trimmed old tool outputs: history is now about %d tokens", tokens)
        return trimmed

    async def compact(self, history: list[Message], client: ModelClient) -> Compaction | None:
        """Summarise the older turns of ``history`` (see ``context.compact.compact``).

        Raises:
            ModelError: if the summarising call fails.
        """
        return await compact(history, self.recent_start(history), client)
