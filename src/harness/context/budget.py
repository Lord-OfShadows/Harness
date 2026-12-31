"""Rough token counts and clipping of long text (D-66).

Counts are estimates (about 4 characters per token for English and code): good enough to
decide when to shorten the history, and they need no tokenizer or API call.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable

from harness.types import Message

CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 4
"""Role markers and framing each message costs on top of its text."""


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_message(message: Message) -> int:
    tokens = MESSAGE_OVERHEAD_TOKENS + estimate_tokens(message.content or "")
    for call in message.tool_calls:
        arguments = json.dumps(dict(call.arguments), ensure_ascii=False, default=str)
        tokens += estimate_tokens(call.name) + estimate_tokens(arguments)
    return tokens


def estimate_history(messages: Iterable[Message]) -> int:
    return sum(estimate_message(message) for message in messages)


def clip_text(text: str, max_chars: int) -> str:
    """``text`` if it fits, else its start and end around a note saying how much was cut.

    Two thirds of the room goes to the start (what a file or command output begins with)
    and one third to the end (where test failures and summaries are).
    """
    if len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = max_chars - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n[... {cut:,} characters cut to save context ...]\n{text[-tail:]}"
