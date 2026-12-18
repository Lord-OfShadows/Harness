"""Core, provider-neutral types for Harness.

Everything inside Harness speaks these types. Provider adapters (``models/gemini.py``,
``models/ollama.py``) translate to and from the provider's own types *at the edge*, so
the agent loop, tools, and tests never depend on a vendor SDK.

TODO(Arjun): decide the fields of every class below. The docstrings list the questions
each design has to answer. They deliberately do not prescribe the answers. Record
the non-obvious choices in DECISIONS.md.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Message(BaseModel):
    """One entry in the conversation history sent to the model.

    The model API is stateless: the full list of Messages is sent on every call, so this
    type *is* the conversation.

    Questions to answer when choosing fields:
    - Which roles exist (system / user / assistant / tool)? A plain ``str`` or a
      ``Literal``/``Enum``?
    - Can one message carry both text *and* tool calls (assistants often do both)?
    - How does a tool-result message point back to the ``ToolCall`` it answers?
    - Is content always text, or do you want room for other parts later?
    - Should it be immutable (``model_config = ConfigDict(frozen=True)``)?

    ``provider_data`` (D-1) is opaque, adapter-only data: an adapter may store
    provider-specific values here when translating a reply inward and must send them
    back unchanged when translating outward. Nothing outside ``harness/models/`` reads
    or writes it.
    """

    provider_data: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    """A request *from the model* to run one tool with some arguments.

    The model never runs tools; it emits ToolCalls and the harness runs them.

    Questions to answer when choosing fields:
    - How is each call identified, so its result can be matched to it (Gemini may not
      give you an id; Ollama may not either, so who generates one)?
    - What type are the arguments: raw ``dict[str, Any]`` or a JSON string? What happens
      when the model emits arguments that are not valid JSON?

    ``provider_data`` (D-1): opaque, adapter-only data, round-tripped unchanged. Gemini's
    thought signature for this function call lives here; Gemini 3+ rejects the next
    request if it is not sent back.
    """

    provider_data: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """The outcome of running one ToolCall, sent back to the model.

    Questions to answer when choosing fields:
    - How does it reference its ToolCall?
    - How is a failure represented? (Milestone 2: errors are returned to the model as
      results, not raised, so the model can react.)
    - Is output always a string, or structured?
    """


class ToolSpec(BaseModel):
    """The declaration of a tool the model is allowed to call (name, purpose, inputs).

    Not in the original CLAUDE.md type list: added so ``ModelClient.generate`` has a
    provider-neutral way to receive tool declarations. Milestone 3 will generate these
    from Pydantic models; for now it only needs to be translatable to Gemini's
    ``FunctionDeclaration`` and Ollama's ``tools`` JSON.

    Questions to answer when choosing fields:
    - How are parameters described: a JSON Schema ``dict``?
    - What constraints on the name (both providers restrict characters/length)?
    """


class Usage(BaseModel):
    """Token accounting for one model call.

    Feeds the rate limiter (tokens/minute) and lets you report cost per session.

    Questions to answer when choosing fields:
    - Which counts: input/prompt, output/completion, total? Anything provider-specific
      (cached tokens, "thinking" tokens)?
    - How do you represent "the provider didn't report usage": ``0`` or ``None``?
    - Do you need to add two Usage objects together (``__add__``) for session totals?
    """


class ModelResponse(BaseModel):
    """What a ModelClient returns from one ``generate`` call.

    Questions to answer when choosing fields:
    - Is the reply a ``Message`` (so the loop can append it straight to history) or
      separate text + tool_calls fields?
    - Where does ``Usage`` live?
    - Do you need a stop/finish reason (e.g. stop, max tokens, safety block, tool calls)?
      The agent loop's stop conditions in Milestone 2 will depend on this.
    - Do you keep the raw provider response for debugging/tracing?
    """
