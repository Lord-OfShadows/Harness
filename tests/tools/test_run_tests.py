"""Tests for harness.tools.builtin.run_tests.

The commands run the current Python interpreter, so the tests need nothing installed.
"""

import asyncio
import os
import sys
from pathlib import Path

import pytest

from harness.errors import ToolError
from harness.tools.builtin.run_tests import (
    MAX_OUTPUT_CHARS,
    RunTestsArgs,
    RunTestsTool,
    TestCommand,
    TestStatus,
    detect_test_command,
    parse_test_status,
    scrubbed_env,
)

ENV = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}


def python(code: str) -> TestCommand:
    """A command that runs ``code`` with this interpreter; the target, if any, is argv[1]."""
    return TestCommand((sys.executable, "-c", code))


async def run(tool: RunTestsTool, target: str = "") -> str:
    return await tool.run(RunTestsArgs(target=target))


# --- detect_test_command --------------------------------------------------------------


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (["go.mod"], TestCommand(("go", "test"), ("./...",))),
        (["pyproject.toml", "uv.lock"], TestCommand(("uv", "run", "pytest", "-q"))),
        (["pyproject.toml"], TestCommand(("python", "-m", "pytest", "-q"))),
        (["pytest.ini"], TestCommand(("python", "-m", "pytest", "-q"))),
        (["package.json"], TestCommand(("npm", "test", "--"))),
        ([], None),
    ],
)
def test_detects_command_from_repo_files(
    tmp_path: Path, files: list[str], expected: TestCommand | None
) -> None:
    for name in files:
        (tmp_path / name).write_text("")
    assert detect_test_command(tmp_path) == expected


def test_scrubbed_env_drops_secret_looking_variables() -> None:
    env = {"PATH": "p", "GEMINI_API_KEY": "k", "GH_TOKEN": "t", "db_password": "x", "HOME": "h"}
    assert scrubbed_env(env) == {"PATH": "p", "HOME": "h"}


# --- running --------------------------------------------------------------------------


async def test_passing_run_reports_exit_code_and_output(tmp_path: Path) -> None:
    tool = RunTestsTool(tmp_path, python("print('3 passed')"), env=ENV)
    out = await run(tool)
    assert "\nexit code 0 (passed)\n\n3 passed" in out
    assert out.startswith("$ ")


async def test_failing_run_is_a_normal_result_not_an_error(tmp_path: Path) -> None:
    code = "import sys; print('1 failed'); sys.exit(1)"
    out = await run(RunTestsTool(tmp_path, python(code), env=ENV))
    assert "exit code 1 (failed)" in out
    assert out.endswith("1 failed")


async def test_runs_in_repo_root_and_includes_stderr(tmp_path: Path) -> None:
    code = "import os, sys; print(os.getcwd()); print('oops', file=sys.stderr)"
    out = await run(RunTestsTool(tmp_path, python(code), env=ENV))
    assert str(tmp_path.resolve()) in out
    assert "oops" in out


async def test_secret_env_vars_are_not_visible(tmp_path: Path) -> None:
    code = "import os; print(sorted(k for k in os.environ if 'KEY' in k.upper()))"
    tool = RunTestsTool(tmp_path, python(code), env={**ENV, "GEMINI_API_KEY": "secret"})
    assert (await run(tool)).endswith("[]")


async def test_target_is_appended_and_default_target_used_otherwise(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    command = TestCommand((sys.executable, "-c", "import sys; print(sys.argv[1:])"), ("all",))
    tool = RunTestsTool(tmp_path, command, env=ENV)
    assert (await run(tool)).endswith("['all']")
    assert (await run(tool, "tests/test_x.py::test_y")).endswith("['tests/test_x.py::test_y']")


@pytest.mark.parametrize("target", ["--co", "-k x", "../outside", "/etc/passwd"])
async def test_rejects_options_and_paths_outside_repo(tmp_path: Path, target: str) -> None:
    tool = RunTestsTool(tmp_path, python("print('ran')"), env=ENV)
    with pytest.raises(ToolError):
        await run(tool, target)


async def test_go_style_target_is_checked_without_the_dots(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    tool = RunTestsTool(tmp_path, python("print('ok')"), env=ENV)
    assert (await run(tool, "./pkg/...")).endswith("ok")
    with pytest.raises(ToolError, match="outside"):
        await run(tool, "../other/...")


async def test_timeout_kills_the_process(tmp_path: Path) -> None:
    tool = RunTestsTool(tmp_path, python("import time; time.sleep(30)"), timeout=0.5, env=ENV)
    with pytest.raises(ToolError, match=r"timed out after 0\.5 seconds"):
        await run(tool)


async def test_long_output_keeps_the_end(tmp_path: Path) -> None:
    code = f"print('start' + 'x' * {MAX_OUTPUT_CHARS * 2}); print('SUMMARY')"
    out = await run(RunTestsTool(tmp_path, python(code), env=ENV))
    assert out.endswith("SUMMARY")
    kept = out.split("characters cut]\n", 1)[1]
    assert "start" not in kept
    assert len(kept) == MAX_OUTPUT_CHARS
    assert "\r" not in out


async def test_unknown_command_or_missing_program_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="--test-command"):
        await run(RunTestsTool(tmp_path, env=ENV))
    missing = RunTestsTool(tmp_path, TestCommand(("no-such-program-xyz",)), env=ENV)
    with pytest.raises(ToolError, match="not installed"):
        await run(missing)


# --- parse_test_status ------------------------------------------------------------------


async def test_status_parsed_from_real_output(tmp_path: Path) -> None:
    code = "import sys; print('lots of output'); print('=== 1 failed, 3 passed in 0.12s ==='); "
    code += "sys.exit(1)"
    out = await run(RunTestsTool(tmp_path, python(code), env=ENV))
    assert parse_test_status(out) == TestStatus(1, False, "1 failed, 3 passed in 0.12s")


async def test_status_of_a_silent_passing_run_has_no_summary(tmp_path: Path) -> None:
    out = await run(RunTestsTool(tmp_path, python("pass"), env=ENV))
    assert parse_test_status(out) == TestStatus(0, True, "")


@pytest.mark.parametrize(
    "output",
    ["", "just text", "$ go test\nsomething else", "no dollar\nexit code 0 (passed)"],
)
def test_status_is_none_for_other_text(output: str) -> None:
    assert parse_test_status(output) is None


async def test_timeout_kills_processes_the_tests_started(tmp_path: Path) -> None:
    from tests.test_process import find_child, gone_within, tree_command

    marker = 1061 + os.getpid() % 1000
    tool = RunTestsTool(tmp_path, TestCommand(tree_command(marker)), timeout=5)
    run = asyncio.create_task(tool.run(RunTestsArgs()))
    child = await asyncio.to_thread(find_child, marker)
    with pytest.raises(ToolError, match="timed out"):
        await run
    assert gone_within(child, 10)
