"""Tests for harness.evals.report and the eval commands in harness.cli."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path

import pytest

from harness.cli import EXIT_CONFIG, eval_report, main, run_evals
from harness.evals.report import (
    format_comparison,
    format_result,
    format_summary,
    options_label,
    results_filename,
)
from harness.evals.runner import EvalOptions, EvalRun, EvalSummary, TaskResult, save_run
from harness.models.fake import FakeModelClient
from harness.types import Message, ModelResponse, StopReason, ToolCall

BUGFIX = Path(__file__).parents[2] / "evals" / "tasks" / "bugfix.json"
WHEN = datetime(2026, 12, 31, 14, 5, tzinfo=UTC)


def result(task_id: str, passed: bool, steps: int = 4, **extra: object) -> TaskResult:
    return TaskResult.model_validate(
        {
            "id": task_id,
            "repo": "r",
            "passed": passed,
            "tests_passed": passed,
            "stop": "finished",
            "steps": steps,
            "input_tokens": 1234,
            "seconds": 3.0,
            **extra,
        }
    )


def run_of(label: str, results: list[TaskResult], complete: bool = True) -> EvalRun:
    return EvalRun(
        task_set="bugfix",
        label=label,
        model="gemini:m",
        options=EvalOptions(),
        started_at=WHEN,
        complete=complete,
        results=results,
        summary=EvalSummary.of(results),
    )


@pytest.mark.parametrize(
    ("plan", "check", "label"),
    [(False, False, "baseline"), (True, False, "plan"), (True, True, "plan-check")],
)
def test_options_label(plan: bool, check: bool, label: str) -> None:
    assert options_label(EvalOptions(plan=plan, check=check)) == label


def test_results_filename_is_safe_and_sortable() -> None:
    name = results_filename(WHEN, "gemini:gemini-3.5-flash-lite", "Plan Check")
    assert name == "20261231T1405Z-gemini-3.5-flash-lite-plan-check.json"


def test_format_result_and_summary() -> None:
    line = format_result(result("t1", False, tampered=["tests/a.py"]))
    assert line.startswith("FAIL t1 ")
    assert line.endswith("finished  (changed tests/a.py)")
    run = run_of("x", [result("t1", True), result("t2", False)], complete=False)
    assert format_summary(run).startswith("1/2 passed (50%), 4.0 steps on average")
    assert format_summary(run).endswith("[incomplete]")


def test_format_comparison_lines_up_runs() -> None:
    a = run_of("baseline", [result("t1", True, 3), result("t2", False, 9)])
    b = run_of("plan", [result("t1", True, 5)])
    lines = format_comparison([a, b]).splitlines()
    assert lines[0].split() == ["task", "bugfix/baseline", "bugfix/plan"]
    assert lines[1].split() == ["t1", "PASS", "(3)", "PASS", "(5)"]
    assert lines[2].split() == ["t2", "fail", "(9)", "-"]
    assert lines[4].split()[:4] == ["pass", "rate", "50%", "(1/2)"]
    assert lines[-1].split() == ["model", "gemini:m"]
    other = run_of("x", [result("t1", True)]).model_copy(update={"model": "ollama:q"})
    assert "(ollama:q)" in format_comparison([a, other]).splitlines()[0]


def reply(text: str | None, *calls: ToolCall) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=text, tool_calls=calls),
        stop_reason=StopReason.TOOL_CALLS if calls else StopReason.END_TURN,
    )


class ClosingFake(FakeModelClient):
    closed = False

    async def aclose(self) -> None:
        self.closed = True


async def test_run_evals_prints_lines_writes_results_and_closes(tmp_path: Path) -> None:
    fix = ToolCall(
        id="1",
        name="edit_file",
        arguments={"path": "textkit/slug.py", "old_text": 'r"[a-z]+"', "new_text": 'r"[a-z0-9]+"'},
    )
    client = ClosingFake([reply(None, fix), reply("fixed")])
    out = io.StringIO()
    complete = await run_evals(
        BUGFIX,
        client,
        EvalOptions(),
        task_ids=["textkit-slug-digits"],
        results_dir=tmp_path,
        out=out,
    )
    assert complete and client.closed
    lines = out.getvalue().splitlines()
    assert lines[0] == "bugfix: 1 task(s) with fake (baseline)"
    assert lines[1].startswith("PASS textkit-slug-digits")
    assert lines[2].startswith("1/1 passed (100%)")
    (saved,) = tmp_path.glob("*-fake-baseline.json")
    assert lines[3] == f"results: {saved}"


def test_eval_report_reads_files_and_rejects_bad_ones(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    save_run(run_of("baseline", [result("t1", True)]), path)
    out = io.StringIO()
    eval_report([path], out=out)
    assert "t1" in out.getvalue()
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    assert main(["eval-report", str(bad)]) == EXIT_CONFIG


def test_eval_command_rejects_unknown_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "m")
    assert main(["eval", str(BUGFIX), "--task", "nope", "--no-trace"]) == EXIT_CONFIG
