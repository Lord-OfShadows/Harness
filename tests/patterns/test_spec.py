"""Tests for harness.patterns.spec."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.errors import ConfigError
from harness.models.fake import FakeModelClient
from harness.patterns.spec import (
    MAX_SPEC_CHARS,
    REVIEW_PROMPT,
    ReviewCheck,
    load_spec,
    parse_verdict,
    spec_task,
)
from harness.types import Message, ModelResponse, StopReason, ToolCall, Usage


def text(content: str) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=content),
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=7),
    )


def test_load_spec_reads_and_validates(tmp_path: Path) -> None:
    path = tmp_path / "spec.md"
    path.write_text("  # Add retries\n", encoding="utf-8")
    assert load_spec(path) == "# Add retries"
    path.write_text("   ", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        load_spec(path)
    path.write_text("x" * (MAX_SPEC_CHARS + 1), encoding="utf-8")
    with pytest.raises(ConfigError, match="over"):
        load_spec(path)
    with pytest.raises(ConfigError, match="can't read"):
        load_spec(tmp_path / "missing.md")


def test_spec_task_wraps_the_spec() -> None:
    task = spec_task("# Spec")
    assert task.startswith("Implement the specification below.")
    assert task.endswith("\n\n# Spec")


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("all met\nVERDICT: PASS", True),
        ("missing x\nVERDICT: FAIL", False),
        ("**VERDICT: pass**", True),
        ("VERDICT: PASS\nwait, no\nVERDICT: FAIL", False),
        ("looks fine", None),
    ],
)
def test_parse_verdict(reply: str, verdict: bool | None) -> None:
    assert parse_verdict(reply) is verdict


async def test_review_check_sends_spec_and_transcript() -> None:
    call = ToolCall(id="1", name="edit_file", arguments={"path": "a.go"})
    history = [
        Message(role="system", content="sys"),
        Message(role="user", content="task"),
        Message(role="assistant", content=None, tool_calls=(call,)),
        Message(role="tool", content="edited a.go", tool_call_id="1", name="edit_file"),
        Message(role="assistant", content="Done: retries added."),
    ]
    client = FakeModelClient([text("1. retries: met (edit_file a.go)\nVERDICT: PASS")])
    result = await ReviewCheck("# Spec\n- retries").check(client, history)
    assert result.passed and result.usage.input_tokens == 7
    (request, tools) = client.calls[0]
    assert tools is None and request[0].content == REVIEW_PROMPT
    body = request[1].content or ""
    assert body.startswith("# Specification\n\n# Spec\n- retries\n\n# Transcript")
    assert "edited a.go" in body and "agent: Done: retries added." in body
    assert "sys" not in body


async def test_review_without_verdict_fails() -> None:
    result = await ReviewCheck("s").check(FakeModelClient([text("hmm")]), [])
    assert not result.passed and "no VERDICT line" in result.report
