"""Events the agent core emits while it runs.

The agent core never prints or reads from the terminal. It reports progress by emitting
these events, and each front-end decides what to do with them: the CLI prints them
(``harness.cli.render_event``), the API streams them over SSE (Milestone 10), and tracing
writes them to a JSON file (Milestones 2-3). Tests collect them in a list.

TODO(Arjun): decide the fields of every class below, as with ``harness/types.py``. The
docstrings list the questions to answer; they do not prescribe the answers. Log the
choices in DECISIONS.md.

Already decided:
- ``AgentCore.run_loop`` is an async generator that yields these events; there is no
  callback (D-5).
- Each event has a ``type: Literal[...]`` field with a default, so the JSON form is
  self-describing (``{"type": "tool_finished", ...}``) for traces and SSE. ``Event`` is
  the union of all of them, discriminated on ``type`` (D-5).
- The names follow the Working rules in CLAUDE.md. The rule's "ToolResult" event is
  ``ToolFinished`` here, because ``harness.types.ToolResult`` is the type it carries
  (D-23).
- Every run ends with exactly one ``Done`` or ``Error``, and it is the last event (D-23).

Order of events in one run::

    StepStarted
      ModelText            (if the reply has text)
      ToolCallRequested    (once per tool call in the reply)
        PermissionRequired (only when the policy says ASK)
        ToolFinished       (every requested call gets one, denied or not)
    StepStarted ...
    Done | Error

Open questions that apply to all events:
- Common fields: does every event carry a step number? A timestamp? A run id (the API
  will run several tasks at once)?
- Should events be immutable (``frozen=True``)? Front-ends must not change what the
  core reported.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter


class StepStarted(BaseModel):
    """One iteration of the loop is starting: the core is about to call the model.

    Questions to answer when choosing fields:
    - Step number: does it start at 0 or 1, and is it the same number ``max_steps`` is
      counted against?
    - Should the first step also carry the task, the model name (``ModelClient.name``)
      and the tool names, so a trace is understandable on its own? Or is that a
      separate ``RunStarted`` event?
    """

    type: Literal["step_started"] = "step_started"


class ModelText(BaseModel):
    """The model's reply for this step contained text (its "reasoning" in ReAct terms,
    or the final answer).

    Questions to answer when choosing fields:
    - Only the text, or also this call's ``Usage`` so front-ends can show token totals
      live?
    - Is it emitted when the text is empty or whitespace only?
    """

    type: Literal["model_text"] = "model_text"


class ToolCallRequested(BaseModel):
    """The model asked for one tool call. Emitted once per call, before the permission
    check.

    Questions to answer when choosing fields:
    - Carry the whole ``ToolCall``, or only its id, name and arguments? (``provider_data``
      is adapter-only, D-1; front-ends have no use for it.)
    - Should the policy's ``Decision`` be recorded here, or only in ``ToolFinished``?
    """

    type: Literal["tool_call_requested"] = "tool_call_requested"


class PermissionRequired(BaseModel):
    """The policy returned ``ASK`` for a call. Emitted just before the core awaits
    ``Approver.approve(call)``.

    The answer comes back through the injected ``Approver``, not through this event
    (D-6). The CLI may use this event to show context before ``StdinApprover`` prompts;
    the API can tell its client that a run is waiting.

    Questions to answer when choosing fields:
    - The call id (to link it to ``ToolCallRequested``) and the decision's reason?
    - Is the approver's answer reported in its own event, or only visible from the
      ``ToolFinished`` that follows (an error result when refused)?
    """

    type: Literal["permission_required"] = "permission_required"


class ToolFinished(BaseModel):
    """One tool call is settled: it ran (successfully or not), or it was denied or
    refused. Every ``ToolCallRequested`` gets exactly one ``ToolFinished``.

    Questions to answer when choosing fields:
    - Carry the whole ``ToolResult``? Tool output can be large (a whole file): does the
      event carry it all, or a truncated preview for display?
    - Do you record how long the tool took?
    - How does a front-end tell "ran and failed" from "denied" from "refused by the
      user"? A field, or only the result text?
    """

    type: Literal["tool_finished"] = "tool_finished"


class Done(BaseModel):
    """The run ended normally. Always the last event of the run when there is no
    ``Error``.

    Stop reasons (D-24): the model replied without tool calls (finished),
    ``max_steps`` was reached, or ``max_errors_in_a_row`` error results came in a row.

    Questions to answer when choosing fields:
    - The stop reason as a ``Literal`` or ``StrEnum``?
    - The final answer text, when there is one (it is also in the last ``ModelText``)?
    - Total ``Usage`` and the number of steps for the run.
    """

    type: Literal["done"] = "done"


class Error(BaseModel):
    """The run ended because the model call failed after retries (a ``ModelError``).
    Always the last event of the run when emitted.

    Questions to answer when choosing fields:
    - The error message, and its class name (``QuotaExhaustedError`` tells the user
      something different from ``AuthenticationError``)?
    - Total ``Usage`` and steps so far, as in ``Done``?
    """

    type: Literal["error"] = "error"


Event = Annotated[
    StepStarted | ModelText | ToolCallRequested | PermissionRequired | ToolFinished | Done | Error,
    Field(discriminator="type"),
]
"""Every event the core can emit, discriminated on ``type`` (D-5)."""

event_adapter: TypeAdapter[Event] = TypeAdapter(Event)
"""Parses and dumps any ``Event``: ``event_adapter.validate_json(raw)`` returns the right
class for the ``type`` in ``raw``. For traces (M2-3) and the API (M10)."""
