"""What one API run does: clone, run the agent in the clone, report the diff, delete it (D-82)."""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import AsyncGenerator
from pathlib import Path

from harness.agent.events import Event
from harness.agent.loop import SYSTEM_PROMPT, AgentCore
from harness.api.config import ApiConfig
from harness.api.repo import clone, git_diff, remove_tree
from harness.api.runs import Executor, Run
from harness.context.manager import ContextManager
from harness.errors import HarnessError
from harness.models.base import ModelClient
from harness.patterns.check import TestsCheck
from harness.patterns.plan import Planner
from harness.tools.builtin.edit_file import EditFileTool
from harness.tools.builtin.grep import GrepTool
from harness.tools.builtin.list_dir import ListDirTool
from harness.tools.builtin.read_file import ReadFileTool
from harness.tools.builtin.run_tests import RunTestsTool, detect_test_command
from harness.tools.permissions import AutoApprover, PermissionPolicy, Verdict
from harness.tools.registry import ToolRegistry

NO_TESTS_NOTE = """
- This server can't run the repository's tests: check your changes by reading the code."""


def build_server_core(root: Path, client: ModelClient, config: ApiConfig, run: Run) -> AgentCore:
    """The agent for one run: no one to ask, so every tool is allowed or denied up front.

    Reading and editing the clone are allowed; ``run_tests`` exists only if the server
    allows tests and a test command is found; anything else is denied.

    Raises:
        HarnessError: ``check`` was asked for but tests can't run here.
    """
    registry = ToolRegistry()
    for tool in (ReadFileTool(root), ListDirTool(root), GrepTool(root), EditFileTool(root)):
        registry.register(tool)
    command = detect_test_command(root) if config.allow_tests else None
    if command is not None:
        registry.register(RunTestsTool(root, command))
    if run.request.check and command is None:
        raise HarnessError(
            "check needs the repository's tests, which this server can't run"
            if not config.allow_tests
            else "check needs a test command, and none was found in the repository"
        )
    policy = PermissionPolicy(
        {spec.name: Verdict.ALLOW for spec in registry.specs()}, default=Verdict.DENY
    )
    return AgentCore(
        client=client,
        registry=registry,
        policy=policy,
        approver=AutoApprover(False),
        max_steps=config.max_steps,
        system_prompt=SYSTEM_PROMPT + ("" if command is not None else NO_TESTS_NOTE),
        context=ContextManager(),
        planner=Planner() if run.request.plan else None,
        checker=TestsCheck(registry) if run.request.check else None,
    )


def make_executor(client: ModelClient, config: ApiConfig) -> Executor:
    """An executor that shares ``client`` (and so its rate limiter) between runs."""

    async def execute(run: Run) -> AsyncGenerator[Event]:
        scratch = Path(tempfile.mkdtemp(prefix="harness-run-"))
        try:
            root = scratch / "repo"
            await clone(run.request.repo, root)
            core = build_server_core(root, client, config, run)
            try:
                async for event in core.run_loop(run.request.task):
                    yield event
            finally:
                run.update(diff=await git_diff(root) or None)
        finally:
            await asyncio.to_thread(remove_tree, scratch)

    return execute
