"""``run_tests``: run the repository's test command and report the result (D-41).

The model never chooses the command: the harness detects it (or the user sets it), and
the model may only narrow it to a target inside the repo. The command runs without a
shell, with a timeout and without secret environment variables.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.errors import ToolError
from harness.process import kill_tree, new_group
from harness.tools.builtin._paths import resolve_inside
from harness.tools.registry import Tool

DEFAULT_TIMEOUT = 300.0
MAX_OUTPUT_CHARS = 8_000
SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)


@dataclass(frozen=True)
class TestCommand:
    """``base`` is always run; ``default_target`` is appended when the model gives none."""

    __test__ = False  # not a pytest test class

    base: tuple[str, ...]
    default_target: tuple[str, ...] = field(default=())


def detect_test_command(root: Path) -> TestCommand | None:
    """Guess the test command from the files in ``root``, or ``None`` if unknown."""
    if (root / "go.mod").exists():
        return TestCommand(("go", "test"), ("./...",))
    python_markers = ("pyproject.toml", "pytest.ini", "setup.cfg", "setup.py")
    if any((root / name).exists() for name in python_markers):
        if (root / "uv.lock").exists():
            return TestCommand(("uv", "run", "pytest", "-q"))
        return TestCommand(("python", "-m", "pytest", "-q"))
    if (root / "package.json").exists():
        return TestCommand(("npm", "test", "--"))
    return None


def scrubbed_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` without variables whose names look like secrets."""
    return {name: value for name, value in env.items() if not SECRET_ENV.search(name)}


class RunTestsArgs(BaseModel):
    """Arguments the model sends to ``run_tests``."""

    model_config = ConfigDict(extra="forbid")

    target: str = Field(
        default="",
        description=(
            "Test file, directory or test id to run instead of the whole suite, relative "
            "to the repo root (e.g. 'tests/test_x.py::test_y' or './pkg/...'). Empty: all."
        ),
    )


class RunTestsTool(Tool[RunTestsArgs]):
    """Runs a fixed test command in ``root``."""

    name = "run_tests"
    description = (
        "Run the repository's tests (all of them, or one target) and return the exit "
        "code and the end of the output. Use it to check a fix."
    )
    args_model = RunTestsArgs

    def __init__(
        self,
        root: Path,
        command: TestCommand | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.root = root.resolve()
        self.command = command if command is not None else detect_test_command(self.root)
        self.timeout = timeout
        self.env = scrubbed_env(os.environ if env is None else env)

    async def run(self, args: RunTestsArgs) -> str:
        if self.command is None:
            raise ToolError(
                "no test command is known for this repository; the user can set one "
                "with --test-command"
            )
        argv = [*self.command.base, *self._target(args.target)]
        program = shutil.which(argv[0], path=self.env.get("PATH"))
        if program is None:
            raise ToolError(f"{argv[0]!r} is not installed or not on PATH")
        try:
            proc = await asyncio.create_subprocess_exec(
                program,
                *argv[1:],
                cwd=self.root,
                env=self.env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                **new_group(),
            )
        except OSError as exc:
            raise ToolError(f"could not start {argv[0]!r}: {exc}") from None
        try:
            raw, _ = await asyncio.wait_for(proc.communicate(), self.timeout)
        except TimeoutError:
            await kill_tree(proc)
            raise ToolError(f"tests timed out after {self.timeout:g} seconds") from None
        except asyncio.CancelledError:
            await kill_tree(proc)
            raise
        status = "passed" if proc.returncode == 0 else "failed"
        output = _tail(raw.decode("utf-8", errors="replace").replace("\r\n", "\n").strip())
        command = " ".join(argv)
        return f"$ {command}\nexit code {proc.returncode} ({status})\n\n{output}".rstrip()

    def _target(self, target: str) -> Sequence[str]:
        if not target.strip():
            assert self.command is not None
            return self.command.default_target
        target = target.strip()
        if target.startswith("-"):
            raise ToolError("target must be a path or test id, not an option")
        # Check the path part only: "tests/x.py::test_y" -> "tests/x.py", "./pkg/..." -> "./pkg".
        path_part = target.split("::", 1)[0].removesuffix("/...").removesuffix("...")
        resolve_inside(self.root, path_part or ".")
        return (target,)


@dataclass(frozen=True)
class TestStatus:
    """What a ``run_tests`` result says, for front-ends to display."""

    __test__ = False

    exit_code: int
    passed: bool
    summary: str
    """The last non-empty output line, where runners print their totals; may be empty."""


_STATUS_LINE = re.compile(r"exit code (-?\d+) \((passed|failed)\)")


def parse_test_status(output: str) -> TestStatus | None:
    """Read back the status from a ``run_tests`` result, or ``None`` if it isn't one."""
    lines = output.splitlines()
    if len(lines) < 2 or not lines[0].startswith("$ "):
        return None
    match = _STATUS_LINE.fullmatch(lines[1])
    if match is None:
        return None
    body = [line.strip() for line in lines[2:] if line.strip()]
    summary = body[-1].strip("= ") if body else ""
    return TestStatus(int(match[1]), match[2] == "passed", summary)


def _tail(text: str) -> str:
    """The end of the output, where test runners print failures and the summary."""
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    cut = len(text) - MAX_OUTPUT_CHARS
    return f"[first {cut:,} characters cut]\n" + text[cut:]
