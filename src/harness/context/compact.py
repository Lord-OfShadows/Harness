"""Compaction: summarising the older part of a long run with one model call (D-68)."""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict

from harness.context.budget import clip_text
from harness.models.base import ModelClient
from harness.types import Message, Usage

PROGRESS_HEADER = "# Progress so far (earlier steps were summarised to save context)"
TRANSCRIPT_OUTPUT_CHARS = 2_000

COMPACT_PROMPT = """\
You summarise the work of a coding agent so it can continue without the full history.
Write the summary for the agent itself, in at most 300 words:
- what it found: files, functions and line numbers that matter, with exact names;
- what it changed, and test results;
- what it tried that failed, so it doesn't repeat it;
- what is left to do.
Only state what the transcript shows. No preamble."""


class Compaction(BaseModel):
    model_config = ConfigDict(frozen=True)

    history: list[Message]
    removed: int
    usage: Usage


def split_task(content: str) -> tuple[str, str]:
    """The original task and any earlier summary in the task message."""
    task, _, summary = content.partition(f"\n\n{PROGRESS_HEADER}\n")
    return task, summary


def render_transcript(messages: list[Message], earlier_summary: str = "") -> str:
    """The messages as plain text for the summariser, long outputs clipped."""
    lines = [f"Earlier summary:\n{earlier_summary}\n"] if earlier_summary else []
    for message in messages:
        if message.role == "assistant":
            if message.content:
                lines.append(f"agent: {message.content}")
            for call in message.tool_calls:
                arguments = json.dumps(dict(call.arguments), ensure_ascii=False, default=str)
                lines.append(f"agent called {call.name}({clip_text(arguments, 500)})")
        elif message.role == "tool":
            status = "error" if message.is_error else "result"
            output = clip_text(message.content or "", TRANSCRIPT_OUTPUT_CHARS)
            lines.append(f"{message.name} {status}:\n{output}")
        else:
            lines.append(f"{message.role}: {message.content}")
    return "\n\n".join(lines)


async def compact(history: list[Message], start: int, client: ModelClient) -> Compaction | None:
    """Summarise ``history[2:start]`` into the task message; ``None`` if there is nothing
    to summarise or the model returned no text.

    Raises:
        ModelError: if the summarising call fails (after the client's retries).
    """
    middle = history[2:start]
    if not middle:
        return None
    task, earlier = split_task(history[1].content or "")
    request = [
        Message(role="system", content=COMPACT_PROMPT),
        Message(role="user", content=render_transcript(middle, earlier)),
    ]
    response = await client.generate(request)
    summary = (response.text or "").strip()
    if not summary:
        return None
    new_task = Message(role="user", content=f"{task}\n\n{PROGRESS_HEADER}\n{summary}")
    return Compaction(
        history=[history[0], new_task, *history[start:]],
        removed=len(middle),
        usage=response.usage,
    )
