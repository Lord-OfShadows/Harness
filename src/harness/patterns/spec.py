"""Spec-driven tasks: the task is a written spec, and a review checks the work against its
acceptance criteria (D-71).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from harness.context.budget import clip_text
from harness.context.compact import render_transcript
from harness.errors import ConfigError
from harness.models.base import ModelClient
from harness.patterns.check import CheckResult
from harness.types import Message

MAX_SPEC_CHARS = 20_000
MAX_TRANSCRIPT_CHARS = 60_000

SPEC_TASK = """\
Implement the specification below. Meet every acceptance criterion it lists, and run the \
tests before you finish. In your final answer, say how each criterion is met.

{spec}"""

REVIEW_PROMPT = """\
You review a coding agent's work against a specification. You get the specification and \
a transcript of what the agent did (tool calls, results and its final answer).

For each acceptance criterion (or each requirement, if none are listed), say in one line \
whether the transcript shows it is met, with the evidence. Count something as met only if \
the transcript shows it was done; a claim in the final answer is not evidence.

End with exactly one line: VERDICT: PASS or VERDICT: FAIL."""

_VERDICT = re.compile(r"^\s*\**VERDICT:\s*(PASS|FAIL)\b", re.IGNORECASE | re.MULTILINE)


def load_spec(path: Path) -> str:
    """The spec's text.

    Raises:
        ConfigError: if the file can't be read, is empty or is over ``MAX_SPEC_CHARS``.
    """
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"can't read spec {path}: {exc}") from None
    if not text:
        raise ConfigError(f"spec {path} is empty")
    if len(text) > MAX_SPEC_CHARS:
        raise ConfigError(f"spec {path} is over {MAX_SPEC_CHARS:,} characters")
    return text


def spec_task(spec: str) -> str:
    return SPEC_TASK.format(spec=spec)


def parse_verdict(text: str) -> bool | None:
    """``True`` for PASS, ``False`` for FAIL (the last verdict line wins), ``None`` if none."""
    matches = _VERDICT.findall(text)
    return matches[-1].upper() == "PASS" if matches else None


class ReviewCheck:
    """Asks the model whether the transcript shows every acceptance criterion met."""

    name = "review"

    def __init__(self, spec: str) -> None:
        self.spec = spec

    async def check(self, client: ModelClient, history: Sequence[Message]) -> CheckResult:
        transcript = clip_text(render_transcript(list(history[2:])), MAX_TRANSCRIPT_CHARS)
        request = [
            Message(role="system", content=REVIEW_PROMPT),
            Message(
                role="user",
                content=f"# Specification\n\n{self.spec}\n\n# Transcript\n\n{transcript}",
            ),
        ]
        response = await client.generate(request)
        report = (response.text or "").strip()
        verdict = parse_verdict(report)
        if verdict is None:
            report += "\n(the review gave no VERDICT line, so it counts as a failure)"
        return CheckResult(passed=verdict is True, report=report, usage=response.usage)
