"""Tests for the memory and skills wiring in harness.cli (D-64, D-65)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

from harness.cli import EXIT_CONFIG, _build_parser, list_skills, main, run_task, show_notes
from harness.errors import ConfigError
from harness.memory.notes import NotesStore
from harness.models.fake import FakeModelClient
from harness.patterns.spec import spec_task
from harness.tools.builtin.run_tests import TestCommand
from harness.tools.permissions import AutoApprover
from harness.types import Message, ModelResponse, StopReason, ToolCall


class ClosingFake(FakeModelClient):
    closed = False

    async def aclose(self) -> None:
        self.closed = True


def reply(text: str | None, *calls: ToolCall) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=text, tool_calls=calls),
        stop_reason=StopReason.TOOL_CALLS if calls else StopReason.END_TURN,
    )


def write_skill(base: Path, name: str, body: str = "do the thing") -> None:
    path = base / name / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"---\nname: {name}\ndescription: {name} help\n---\n{body}\n", encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    return root


async def test_notes_and_agents_md_reach_the_prompt_and_remember_saves(
    repo: Path, tmp_path: Path
) -> None:
    memory = tmp_path / "memory"
    NotesStore.for_repo(repo, memory).add("tests need -race")
    (repo / "AGENTS.md").write_text("Use tabs.", encoding="utf-8")
    remember = ToolCall(id="1", name="remember", arguments={"note": "lease code is in master/"})
    client = ClosingFake([reply(None, remember), reply("done")])
    out = io.StringIO()
    ok = await run_task("t", client, repo, approver=AutoApprover(False), memory_dir=memory, out=out)
    assert ok
    system = client.calls[0][0][0].content or ""
    assert "Use tabs." in system and "tests need -race" in system
    assert "needs approval" not in out.getvalue()
    assert NotesStore.for_repo(repo, memory).notes()[-1].endswith("lease code is in master/")


async def test_without_memory_there_is_no_remember_tool(repo: Path) -> None:
    client = ClosingFake([reply("done")])
    assert await run_task("t", client, repo, approver=AutoApprover(True), out=io.StringIO())
    tools = client.calls[0][1] or []
    assert "remember" not in [t.name for t in tools]
    assert "load_skill" not in [t.name for t in tools]


async def test_skills_are_listed_loadable_and_preloadable(repo: Path, tmp_path: Path) -> None:
    write_skill(repo / ".harness" / "skills", "go-tests", "run go test ./...")
    write_skill(tmp_path / "user", "review", "check the diff")
    load = ToolCall(id="1", name="load_skill", arguments={"name": "go-tests"})
    client = ClosingFake([reply(None, load), reply("done")])
    ok = await run_task(
        "t",
        client,
        repo,
        approver=AutoApprover(False),
        skills_dir=tmp_path / "user",
        skill_names=["review"],
        out=io.StringIO(),
    )
    assert ok
    system = client.calls[0][0][0].content or ""
    assert "- go-tests: go-tests help" in system
    assert "# Skill: review\n\ncheck the diff" in system
    assert client.calls[1][0][-1].content == "run go test ./..."


async def test_unknown_skill_is_a_config_error_and_closes_the_client(repo: Path) -> None:
    client = ClosingFake([])
    with pytest.raises(ConfigError, match="no skill named 'nope'"):
        await run_task("t", client, repo, skill_names=["nope"], out=io.StringIO())
    assert client.closed


def test_show_notes_prints_and_clears(repo: Path, tmp_path: Path) -> None:
    memory = tmp_path / "memory"
    out = io.StringIO()
    show_notes(repo, memory, out=out)
    assert out.getvalue().startswith("no notes for")
    NotesStore.for_repo(repo, memory).add("x")
    out = io.StringIO()
    show_notes(repo, memory, out=out)
    assert out.getvalue().startswith("- ") and out.getvalue().endswith(": x\n")
    show_notes(repo, memory, clear=True, out=io.StringIO())
    assert NotesStore.for_repo(repo, memory).notes() == []


def test_list_skills_prints_skills_and_warnings(repo: Path, tmp_path: Path) -> None:
    out = io.StringIO()
    list_skills(repo, tmp_path / "user", out=out)
    assert out.getvalue() == "no skills found\n"
    write_skill(tmp_path / "user", "review")
    (tmp_path / "user" / "bad").mkdir()
    (tmp_path / "user" / "bad" / "SKILL.md").write_text("x", encoding="utf-8")
    out = io.StringIO()
    list_skills(repo, tmp_path / "user", out=out)
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("review: review help (")
    assert lines[1].startswith("warning: skipped skill")


def test_run_parses_skill_and_memory_flags() -> None:
    args = _build_parser().parse_args(["run", "t", "--skill", "a", "--skill", "b", "--no-memory"])
    assert (args.skill, args.no_memory) == (["a", "b"], True)
    assert _build_parser().parse_args(["run", "t"]).skill == []


async def test_run_task_with_plan_prints_the_plan(repo: Path) -> None:
    client = ClosingFake([reply("1. answer"), reply("done")])
    out = io.StringIO()
    assert await run_task("t", client, repo, approver=AutoApprover(True), plan=True, out=out)
    assert out.getvalue().startswith("-- plan --\n1. answer\n-- step 1 --")


async def test_run_task_with_check_needs_a_test_command(repo: Path) -> None:
    client = ClosingFake([])
    with pytest.raises(ConfigError, match="--check needs a test command"):
        await run_task("t", client, repo, check=True, out=io.StringIO())
    assert client.closed


@pytest.mark.parametrize(("exit_code", "ok"), [(0, True), (1, False)])
async def test_run_task_with_check_runs_the_tests(repo: Path, exit_code: int, ok: bool) -> None:
    command = TestCommand((sys.executable, "-c", f"import sys; sys.exit({exit_code})"))
    client = ClosingFake([reply("done"), reply("done again"), reply("done, really")])
    out = io.StringIO()
    result = await run_task(
        "t",
        client,
        repo,
        test_command=command,
        approver=AutoApprover(False),
        check=True,
        out=out,
    )
    assert result is ok
    text = out.getvalue()
    if ok:
        assert "== check tests passed (attempt 1)" in text and client.remaining == 2
    else:
        assert "== check tests failed (attempt 3)" in text
        assert "stopped: the self-check still fails" in text


async def test_run_task_with_spec_plans_and_reviews(repo: Path) -> None:
    client = ClosingFake(
        [
            reply("1. do it"),  # plan
            reply("done"),  # final answer
            reply("criterion: met\nVERDICT: PASS"),  # review
        ]
    )
    out = io.StringIO()
    ok = await run_task(
        spec_task("# Spec"), client, repo, approver=AutoApprover(False), spec="# Spec", out=out
    )
    assert ok and client.remaining == 0
    text = out.getvalue()
    assert text.startswith("-- plan --")
    assert "== check review passed (attempt 1): VERDICT: PASS" in text


@pytest.mark.parametrize("argv", [["run"], ["run", "t", "--spec", "s.md"]])
def test_run_needs_exactly_one_of_task_and_spec(argv: list[str]) -> None:
    assert main(argv) == EXIT_CONFIG
