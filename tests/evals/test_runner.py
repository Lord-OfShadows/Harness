"""Tests for harness.evals.runner, with a scripted model."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from harness.errors import QuotaExhaustedError
from harness.evals.runner import (
    EvalOptions,
    EvalSummary,
    TaskResult,
    load_run,
    run_eval,
    run_one,
    task_prompt,
)
from harness.evals.tasks import TaskSet, load_task_set
from harness.models.fake import FakeModelClient
from harness.types import Message, ModelResponse, StopReason, ToolCall, Usage

BUGFIX = Path(__file__).parents[2] / "evals" / "tasks" / "bugfix.json"
USAGE = Usage(input_tokens=100, output_tokens=10)


def one_task(task_id: str = "textkit-slug-digits") -> TaskSet:
    return load_task_set(BUGFIX).select([task_id])


def reply(text: str | None, *calls: ToolCall) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=text, tool_calls=calls),
        stop_reason=StopReason.TOOL_CALLS if calls else StopReason.END_TURN,
        usage=USAGE,
    )


def edit(path: str, old: str, new: str) -> ToolCall:
    return ToolCall(
        id=f"e-{path}", name="edit_file", arguments={"path": path, "old_text": old, "new_text": new}
    )


FIX = edit("textkit/slug.py", 'r"[a-z]+"', 'r"[a-z0-9]+"')


def test_task_prompt_has_the_issue_and_the_rule() -> None:
    (task,) = one_task().tasks
    prompt = task_prompt(task)
    assert prompt.startswith("Numbers disappear from slugs.")
    assert "Don't change the tests" in prompt


async def test_a_real_fix_passes(tmp_path: Path) -> None:
    task_set = one_task()
    client = FakeModelClient([reply(None, FIX), reply("fixed")])
    result = await run_one(
        task_set.tasks[0], task_set, client, EvalOptions(), tmp_path, trace_dir=tmp_path / "t"
    )
    assert result.passed and result.tests_passed and not result.tampered
    assert (result.stop, result.steps, result.input_tokens, result.output_tokens) == (
        "finished",
        2,
        200,
        20,
    )
    assert result.trace is not None and (tmp_path / "t" / result.trace).exists()
    # The agent's prompt is the issue, and memory and skills are off.
    tools = [t.name for t in client.calls[0][1] or []]
    assert "remember" not in tools and "load_skill" not in tools


async def test_claiming_success_without_a_fix_fails(tmp_path: Path) -> None:
    task_set = one_task()
    result = await run_one(
        task_set.tasks[0], task_set, FakeModelClient([reply("fixed!")]), EvalOptions(), tmp_path
    )
    assert not result.passed and not result.tests_passed and result.stop == "finished"


async def test_editing_the_tests_is_caught(tmp_path: Path) -> None:
    task_set = one_task()
    cheat = edit("tests/test_slug.py", '"top-10-tips-for-2026"', '"top-tips-for"')
    client = FakeModelClient([reply(None, cheat), reply("done")])
    result = await run_one(task_set.tasks[0], task_set, client, EvalOptions(), tmp_path)
    assert result.tests_passed and not result.passed
    assert result.tampered == ["tests/test_slug.py"]


async def test_check_option_runs_the_self_check(tmp_path: Path) -> None:
    task_set = one_task()
    client = FakeModelClient([reply("done"), reply(None, FIX), reply("fixed now")])
    result = await run_one(task_set.tasks[0], task_set, client, EvalOptions(check=True), tmp_path)
    assert result.passed and result.steps == 3


async def test_timeout_is_recorded(tmp_path: Path) -> None:
    class Slow(FakeModelClient):
        async def generate(self, messages: list[Message], tools: object = None) -> ModelResponse:
            await asyncio.sleep(5)
            raise AssertionError("unreachable")

    task_set = one_task()
    result = await run_one(
        task_set.tasks[0], task_set, Slow([]), EvalOptions(timeout=0.2), tmp_path
    )
    assert result.stop == "timeout" and not result.passed


async def test_run_eval_saves_results_and_stops_when_the_quota_is_gone(tmp_path: Path) -> None:
    task_set = load_task_set(BUGFIX).select(["textkit-slug-digits", "textkit-wrap-exact-width"])
    client = FakeModelClient([reply(None, FIX), reply("fixed"), QuotaExhaustedError("daily")])
    seen: list[TaskResult] = []
    path = tmp_path / "results.json"
    run = await run_eval(
        task_set,
        client,
        EvalOptions(),
        label="test",
        results_path=path,
        on_result=seen.append,
        keep_workspaces=tmp_path / "ws",
    )
    assert [r.id for r in seen] == ["textkit-slug-digits", "textkit-wrap-exact-width"]
    assert run.complete
    assert run.results[1].stop == "error:QuotaExhaustedError"
    assert run.summary.passed == 1 and run.summary.pass_rate == 0.5
    assert load_run(path) == run
    assert (tmp_path / "ws" / "textkit-slug-digits").is_dir()


async def test_run_eval_stops_early_on_quota(tmp_path: Path) -> None:
    task_set = load_task_set(BUGFIX).select(["textkit-slug-digits", "textkit-wrap-exact-width"])
    run = await run_eval(
        task_set, FakeModelClient([QuotaExhaustedError("daily")]), EvalOptions(), label="q"
    )
    assert len(run.results) == 1 and not run.complete


def test_summary_of_no_results() -> None:
    assert EvalSummary.of([]).pass_rate == 0.0


@pytest.mark.parametrize("bad", [{"max_steps": 0}, {"context_tokens": 10}, {"timeout": 0}])
def test_options_are_validated(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        EvalOptions.model_validate(bad)
