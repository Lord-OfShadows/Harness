"""The agent loop: reason -> act -> observe until the task is done (Milestone 2).

Only the signature and contract are here, so that the CLI and tests have something to
wire against. Its tests are written in Milestone 2, together with the body.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from harness.agent.events import Event
from harness.models.base import ModelClient
from harness.tools.permissions import Approver, PermissionPolicy
from harness.tools.registry import ToolRegistry


async def run_loop(
    task: str,
    *,
    client: ModelClient,
    registry: ToolRegistry,
    policy: PermissionPolicy,
    approver: Approver,
    max_steps: int = 20,
) -> AsyncIterator[Event]:
    """Run the agent on ``task``, yielding events, until it gives a final answer or hits
    a stop condition.

    An async generator (D-5): front-ends consume it with
    ``async for event in run_loop(...)``. The CLI prints each event; the API passes the
    generator to FastAPI's ``StreamingResponse`` for SSE; tests collect
    ``[e async for e in run_loop(...)]``.

    Behaviour:
        - Build the starting history (system prompt + the task as a user message).
        - Yield ``RunStarted`` first.
        - Each step: yield ``StepStarted``, call ``client.generate(history,
          registry.specs())``, yield ``ModelReplied``, append the reply to the history.
        - If the reply has no tool calls, it is the final answer: yield ``RunFinished``
          and return.
        - Otherwise, for each tool call: ask ``policy.decide(call)``. ``DENY`` produces
          an error result containing ``decision.reason`` without running (D-6). ``ASK``
          awaits ``approver.approve(call)``; refused means an error result saying the
          user refused. ``ALLOW`` (or approved) runs
          ``registry.execute(call)`` between ``ToolCallStarted`` and
          ``ToolCallFinished``. Append every result to the history.
        - Stop after ``max_steps`` steps even if the model keeps calling tools.

    Contract:
        - Never prints, never calls ``input()``. All output is the events it yields.
        - Tool failures become ``ToolResult`` errors returned to the model, never
          exceptions out of the loop.
        - Exactly one ``RunFinished`` is yielded per run, and it is the last event.
        - The consumer may stop iterating early (the user pressed Ctrl-C, the HTTP
          client disconnected). Python then raises ``GeneratorExit`` inside the
          generator at its current ``yield``: use ``try``/``finally`` for any cleanup.

    Note: until the body contains a ``yield``, Python and mypy treat this function as a
    coroutine, not an async generator. Writing the body fixes that.

    Open questions (M2 decisions):
        - Run several tool calls from one reply in parallel (``asyncio.gather``) or one
          by one? What about order of results?
        - Which model errors end the run, and which become a ``RunFinished`` with an
          error reason rather than an exception?

    Raises:
        ValueError: if ``max_steps < 1`` (raised on the first ``__anext__``, not at the
            call, because generator bodies only start running when iterated).
    """
    raise NotImplementedError("TODO(Arjun): Milestone 2: the agent loop")
