"""Text output for eval runs: one line per task, and runs side by side (D-76)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import datetime

from harness.evals.runner import EvalOptions, EvalRun, TaskResult


def options_label(options: EvalOptions) -> str:
    """``baseline``, ``plan``, ``check`` or ``plan-check``."""
    parts = [name for name, on in (("plan", options.plan), ("check", options.check)) if on]
    return "-".join(parts) or "baseline"


def results_filename(started: datetime, model: str, label: str) -> str:
    """``20261231T1400Z-gemini-3.5-flash-lite-baseline.json``."""
    model_part = re.sub(r"[^a-z0-9.]+", "-", model.lower().removeprefix("gemini:")).strip("-")
    label_part = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or "run"
    return f"{started.strftime('%Y%m%dT%H%MZ')}-{model_part}-{label_part}.json"


def format_result(result: TaskResult) -> str:
    verdict = "PASS" if result.passed else "FAIL"
    line = (
        f"{verdict} {result.id:<32} {result.steps:>2} steps {result.input_tokens:>8,} in "
        f"{result.seconds:>6.1f}s  {result.stop}"
    )
    if result.tampered:
        line += f"  (changed {', '.join(result.tampered)})"
    return line


def format_summary(run: EvalRun) -> str:
    s = run.summary
    status = "" if run.complete else "  [incomplete]"
    return (
        f"{s.passed}/{s.tasks} passed ({s.pass_rate:.0%}), {s.mean_steps} steps on average, "
        f"{s.input_tokens:,} input tokens, {s.seconds:,.0f}s{status}"
    )


def format_comparison(runs: Sequence[EvalRun]) -> str:
    """A table: one row per task, one column per run, then the summaries."""
    models = {run.model for run in runs}
    names = [
        f"{run.task_set}/{run.label}" + ("" if len(models) == 1 else f" ({run.model})")
        for run in runs
    ]
    ids: list[str] = []
    for run in runs:
        ids += [r.id for r in run.results if r.id not in ids]
    width = max([len(i) for i in ids] + [10])
    col = max([len(n) for n in names] + [8])
    lines = [f"{'task':<{width}}  " + "  ".join(f"{n:<{col}}" for n in names)]
    for task_id in ids:
        cells = []
        for run in runs:
            result = next((r for r in run.results if r.id == task_id), None)
            cell = "-" if result is None else ("PASS" if result.passed else "fail")
            if result is not None:
                cell += f" ({result.steps})"
            cells.append(f"{cell:<{col}}")
        lines.append(f"{task_id:<{width}}  " + "  ".join(cells))
    lines.append("")
    rows: list[tuple[str, Callable[[EvalRun], str]]] = [
        (
            "pass rate",
            lambda r: f"{r.summary.pass_rate:.0%} ({r.summary.passed}/{r.summary.tasks})",
        ),
        ("mean steps", lambda r: f"{r.summary.mean_steps}"),
        ("input tokens", lambda r: f"{r.summary.input_tokens:,}"),
        ("time", lambda r: f"{r.summary.seconds:,.0f}s"),
    ]
    for title, value in rows:
        lines.append(f"{title:<{width}}  " + "  ".join(f"{value(r):<{col}}" for r in runs))
    if len(models) == 1:
        lines.append(f"{'model':<{width}}  {next(iter(models))}")
    return "\n".join(line.rstrip() for line in lines)
