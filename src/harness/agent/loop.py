"""The agent core: reason -> act -> observe until the task is done (Milestone 2).

``AgentCore`` holds what a run needs (model client, tool registry, permission policy,
approver, limits). ``run_loop(task)`` runs one task and yields events. The CLI and the
API build an ``AgentCore`` and iterate over ``run_loop``; neither knows how the loop
works inside.

Only the constructor is implemented. ``run_loop`` is Arjun's (see CLAUDE.md, "Working
rules"); its tests are stubbed in ``tests/agent/test_loop.py``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from harness.agent.events import Event
from harness.models.base import ModelClient
from harness.tools.permissions import Approver, PermissionPolicy
from harness.tools.registry import ToolRegistry

DEFAULT_MAX_STEPS = 20
DEFAULT_MAX_ERRORS_IN_A_ROW = 3


class AgentCore:
    """Runs tasks with one model client, tool registry, policy and approver.

    One ``AgentCore`` can run several tasks one after another; each ``run_loop`` call
    starts a fresh history. It keeps no per-run state on ``self``.

    Raises:
        ValueError: if ``max_steps`` or ``max_errors_in_a_row`` is below 1.
    """

    def __init__(
        self,
        *,
        client: ModelClient,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        approver: Approver,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_errors_in_a_row: int = DEFAULT_MAX_ERRORS_IN_A_ROW,
    ) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {max_steps}")
        if max_errors_in_a_row < 1:
            raise ValueError(f"max_errors_in_a_row must be at least 1, got {max_errors_in_a_row}")
        self.client = client
        self.registry = registry
        self.policy = policy
        self.approver = approver
        self.max_steps = max_steps
        self.max_errors_in_a_row = max_errors_in_a_row

    async def run_loop(self, task: str) -> AsyncIterator[Event]:
        """Run the agent on ``task``, yielding events, until it gives a final answer or
        hits a stop condition.

        An async generator (D-5): front-ends consume it with
        ``async for event in core.run_loop(task)``. The CLI prints each event; the API
        passes the generator to FastAPI's ``StreamingResponse`` for SSE; tests collect
        ``[e async for e in core.run_loop(task)]``.

        Behaviour (docs/ARCHITECTURE.md, section 2):
            TODO(Arjun): build the starting history: a system prompt + the task as a
                user message.
            TODO(Arjun): each step: yield ``StepStarted``, then
                ``await self.client.generate(history, self.registry.specs())``. Append
                the reply's message to the history. If it has text, yield ``ModelText``.
            TODO(Arjun): if the reply has no tool calls, it is the final answer: yield
                ``Done`` (finished) and return.
            TODO(Arjun): for each tool call, yield ``ToolCallRequested``, then ask
                ``self.policy.decide(call)``:
                - ``DENY``: don't run it; the result is an error containing
                  ``decision.reason`` (D-6).
                - ``ASK``: yield ``PermissionRequired``, then
                  ``await self.approver.approve(call)``. Refused: an error result saying
                  the user refused. Approved: run it as for ``ALLOW``.
                - ``ALLOW``: ``await self.registry.execute(call)``.
                Yield ``ToolFinished`` with the result. Append every result to the
                history (``Message.from_tool_result``) before the next model call.
            TODO(Arjun): count error results in a row (``ToolResult.is_error``, denials
                and refusals included). After ``self.max_errors_in_a_row`` of them, yield
                ``Done`` (too many errors) and return. A successful result resets the
                count.
            TODO(Arjun): after ``self.max_steps`` model calls, yield ``Done`` (max steps)
                and return, even if the model is still calling tools.
            TODO(Arjun): if ``client.generate`` raises ``ModelError`` (retries are
                already used up by ``RateLimitedClient``), yield ``Error`` and return.
                Other exceptions are bugs: let them propagate.

        Contract:
            - Never prints, never calls ``input()``. All output is the events it yields.
            - Tool failures become ``ToolResult`` errors returned to the model, never
              exceptions out of the loop (``registry.execute`` never raises, D-8).
            - Exactly one ``Done`` or ``Error`` per run, and it is the last event (D-23).
            - Every ``ToolCallRequested`` is followed by exactly one ``ToolFinished``.
            - The consumer may stop iterating early (the user pressed Ctrl-C, the HTTP
              client disconnected). Python then raises ``GeneratorExit`` inside the
              generator at its current ``yield``: use ``try``/``finally`` for any
              cleanup.

        Note: until the body contains a ``yield``, Python and mypy treat this method as
        a coroutine, not an async generator. Writing the body fixes that.

        Open questions (M2 decisions; log them in DECISIONS.md):
            - Run several tool calls from one reply in parallel (``asyncio.gather``) or
              one by one? Results must stay in the same order as the calls either way
              (D-11 matches them by id and name).
            - What does the system prompt say, and where does it live?
        """
        raise NotImplementedError("TODO(Arjun): Milestone 2: the agent loop")
