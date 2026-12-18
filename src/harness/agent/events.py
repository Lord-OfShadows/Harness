"""Events the agent core emits while it runs.

The agent core never prints or reads from the terminal. It reports progress by emitting
these events, and each front-end decides what to do with them: the CLI prints them
(``harness.cli.render_event``), the API streams them over SSE (Milestone 10), and tracing
writes them to a JSON file (Milestones 2-3). Tests collect them in a list.

TODO(Arjun): decide the fields of every class below, as with ``harness/types.py``. The
docstrings list the questions to answer; they do not prescribe the answers. Log the
choices in DECISIONS.md.

Already decided (D-5):
- ``run_loop`` is an async generator that yields these events; there is no callback.
- Each event has a ``type: Literal[...]`` field with a default, so the JSON form is
  self-describing (``{"type": "tool_call_finished", ...}``) for traces and SSE.
  ``Event`` is the union of all of them, discriminated on ``type``: Pydantic picks the
  right class straight from the ``type`` value when parsing JSON.

Open questions that apply to all events:
- Common fields: does every event carry a step number? A timestamp? A run id (the API
  will run several tasks at once)?
- Should events be immutable (``frozen=True``)? Front-ends must not change what the
  core reported.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter


class RunStarted(BaseModel):
    """The run has begun, before the first model call.

    Questions to answer when choosing fields:
    - Does it carry the task text, the model name (``ModelClient.name``) and the tool
      names, so a trace is understandable on its own?
    - Does it carry the limits in force (max steps)?
    """

    type: Literal["run_started"] = "run_started"


class StepStarted(BaseModel):
    """One iteration of the loop is starting: the harness is about to call the model.

    Questions to answer when choosing fields:
    - Step number: does it start at 0 or 1, and is it the same number the max-steps
      limit is counted against?
    """

    type: Literal["step_started"] = "step_started"


class ModelReplied(BaseModel):
    """The model returned a response for this step.

    Questions to answer when choosing fields:
    - Do you include the model's text (its "reasoning" in ReAct terms) so the CLI can
      show it, or only a summary?
    - Do you include this call's ``Usage``, so front-ends can show token totals live?
    """

    type: Literal["model_replied"] = "model_replied"


class ToolCallStarted(BaseModel):
    """The harness is about to run one tool call (after the permission check passed).

    Questions to answer when choosing fields:
    - Carry the whole ``ToolCall``, or only its id, name and arguments?
    - Should the permission decision (allow, or ask-then-approved) be recorded here, or
      in a separate ``PermissionDecided`` event?
    """

    type: Literal["tool_call_started"] = "tool_call_started"


class ToolCallFinished(BaseModel):
    """One tool call has finished, successfully or not.

    Questions to answer when choosing fields:
    - Carry the whole ``ToolResult``? Tool output can be large (a whole file): does the
      event carry it all, or a truncated preview for display?
    - Do you record how long the tool took?
    - A denied call never runs. Is that a ``ToolCallFinished`` with an error result, or
      a separate event?
    """

    type: Literal["tool_call_finished"] = "tool_call_finished"


class RunFinished(BaseModel):
    """The run is over. Always the last event of a run.

    Questions to answer when choosing fields:
    - Why did it stop: final answer, max steps reached, model error, cancelled? An enum
      or ``Literal`` of stop reasons? (This ties to the M2 stop-conditions decision.)
    - The final answer text, when there is one.
    - Total ``Usage`` and number of steps for the run.
    """

    type: Literal["run_finished"] = "run_finished"


Event = Annotated[
    RunStarted | StepStarted | ModelReplied | ToolCallStarted | ToolCallFinished | RunFinished,
    Field(discriminator="type"),
]
"""Every event the core can emit, discriminated on ``type`` (D-5)."""

event_adapter: TypeAdapter[Event] = TypeAdapter(Event)
"""Parses and dumps any ``Event``: ``event_adapter.validate_json(raw)`` returns the right
class for the ``type`` in ``raw``. For traces (M2-3) and the API (M10)."""
