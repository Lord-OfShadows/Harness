import tempfile
from pathlib import Path

import pytest

from harness.agent.events import Done, Event
from harness.api.config import ApiConfig
from harness.api.executor import build_server_core, make_executor
from harness.api.runs import Run, RunRequest
from harness.errors import HarnessError
from harness.models.fake import FakeModelClient
from harness.tools.permissions import Verdict
from harness.types import Message, ModelResponse, StopReason, ToolCall, Usage

TOKENS = frozenset({"t" * 16})


def reply(text: str | None = None, *calls: ToolCall) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=text, tool_calls=calls),
        stop_reason=StopReason.TOOL_CALLS if calls else StopReason.END_TURN,
        usage=Usage(input_tokens=1, output_tokens=1),
    )


def make_run(repo: str, **options: bool) -> Run:
    return Run(RunRequest(repo=repo, task="fix add", **options), "owner")


def python_repo(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    return tmp_path


def test_without_tests_run_tests_is_absent_and_everything_else_denied(tmp_path: Path) -> None:
    core = build_server_core(
        python_repo(tmp_path), FakeModelClient([]), ApiConfig(tokens=TOKENS), make_run("r")
    )
    names = {spec.name for spec in core.registry.specs()}
    assert names == {"read_file", "list_dir", "grep", "edit_file"}
    assert (
        core.policy.decide(ToolCall(id="1", name="edit_file", arguments={})).verdict
        is Verdict.ALLOW
    )
    assert (
        core.policy.decide(ToolCall(id="2", name="anything", arguments={})).verdict is Verdict.DENY
    )
    assert "can't run the repository's tests" in core.system_prompt


def test_tests_are_registered_when_allowed(tmp_path: Path) -> None:
    config = ApiConfig(tokens=TOKENS, allow_tests=True)
    core = build_server_core(python_repo(tmp_path), FakeModelClient([]), config, make_run("r"))
    assert "run_tests" in {spec.name for spec in core.registry.specs()}
    assert "can't run" not in core.system_prompt


def test_check_without_tests_is_refused(tmp_path: Path) -> None:
    with pytest.raises(HarnessError, match="can't run"):
        build_server_core(
            tmp_path, FakeModelClient([]), ApiConfig(tokens=TOKENS), make_run("r", check=True)
        )


async def test_run_clones_edits_reports_the_diff_and_deletes_the_clone(
    origin: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scratch_parent = tmp_path / "scratch"
    scratch_parent.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch_parent))
    edit = ToolCall(
        id="e1",
        name="edit_file",
        arguments={"path": "pkg/calc.py", "old_text": "a - b", "new_text": "a + b"},
    )
    client = FakeModelClient([reply(None, edit), reply("Fixed add.")])
    execute = make_executor(client, ApiConfig(tokens=TOKENS))
    run = make_run(str(origin))
    events: list[Event] = [event async for event in execute(run)]
    last = events[-1]
    assert isinstance(last, Done) and last.final_text == "Fixed add."
    assert run.info.diff is not None and "+    return a + b" in run.info.diff
    assert list(scratch_parent.iterdir()) == []  # the clone is gone
    assert "a - b" in (origin / "pkg" / "calc.py").read_text(encoding="utf-8")  # origin untouched
