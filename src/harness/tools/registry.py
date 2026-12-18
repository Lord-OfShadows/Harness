"""The tool registry: what tools exist, how the model sees them, and how they are run.

One place maps a tool name to its implementation and its ``ToolSpec``. The agent loop
asks the registry for specs (to send to the model) and hands it each ``ToolCall`` to run.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from harness.types import ToolCall, ToolResult, ToolSpec

log = logging.getLogger(__name__)


class Tool[A: BaseModel](ABC):
    """Base class every tool implements (built-in tools now, MCP-backed tools in M4).

    A tool declares its arguments as a Pydantic model (``args_model``). The same model
    produces the JSON Schema sent to the model and validates the arguments the model sends
    back, so the two can never drift apart.

    ``Tool`` is generic over that model (``class ReadFileTool(Tool[ReadFileArgs])``), so
    ``run`` receives the exact argument type and mypy checks field access inside it.
    """

    name: str
    """Unique tool name, as the model will call it. Keep it to ``[a-z0-9_]`` so both
    Gemini and Ollama accept it."""

    description: str
    """What the tool does and when to use it. The model reads this to choose tools, so
    write it for the model."""

    args_model: type[A]
    """Pydantic model describing the tool's arguments. It must set
    ``model_config = ConfigDict(extra="forbid")``: otherwise unknown keys, including
    ``RAW_ARGUMENTS_KEY`` from unparseable JSON, are silently dropped, and a model whose
    fields all have defaults validates a broken call as if it were valid."""

    def spec(self) -> ToolSpec:
        """Return the ``ToolSpec`` the model sees for this tool.

        Build it from ``name``, ``description`` and
        ``args_model.model_json_schema()``.

        Edge cases:
            - Pydantic's schema includes a ``title`` per field and may use ``$defs`` /
              ``$ref`` for nested models. ``extra="forbid"`` also adds
              ``"additionalProperties": false``. Gemini rejects some JSON Schema features.
              Decide whether to strip or inline them here, or in the Gemini adapter.
        """
        raise NotImplementedError("TODO(Arjun): build ToolSpec from args_model")

    @abstractmethod
    async def run(self, args: A) -> str:
        """Do the work and return the output text for the model.

        Args:
            args: An already-validated instance of ``args_model``.

        Returns:
            The text the model will see as the result.

        Raises:
            ToolError: for an expected failure the model should hear about (file not
                found, path outside the repo). The registry turns it into an error
                ``ToolResult``.
        """


class ToolRegistry:
    """Holds tools by name and runs ``ToolCall``s against them."""

    def __init__(self) -> None:
        """Start with no tools."""
        raise NotImplementedError("TODO(Arjun): create the name -> Tool mapping")

    def register(self, tool: Tool[Any]) -> None:
        """Add a tool.

        Raises:
            ValueError: if a tool with the same name is already registered. (Silently
                replacing would hide bugs, e.g. an MCP server shadowing ``read_file``.)
        """
        raise NotImplementedError("TODO(Arjun): register a tool")

    def get(self, name: str) -> Tool[Any] | None:
        """Return the tool called ``name``, or ``None`` if there is none."""
        raise NotImplementedError("TODO(Arjun): look up a tool")

    def specs(self) -> list[ToolSpec]:
        """Specs of all registered tools, in registration order, for ``generate``."""
        raise NotImplementedError("TODO(Arjun): collect specs")

    async def execute(self, call: ToolCall) -> ToolResult:
        """Run one tool call and always return a ``ToolResult``. Never raises (D-8).

        Behaviour:
            - Unknown tool name: error result naming the tool and listing the available
              ones (helps the model recover).
            - Arguments that fail ``args_model`` validation: error result with the
              validation message, so the model can fix its call.
            - ``ToolError`` from ``run``: error result with its message.
            - Any other ``Exception`` from ``run`` (a bug in the tool): error result with
              a short message, ``"internal error in <tool name>"``, and the full
              traceback logged with ``log.exception(...)``. The model gets no traceback,
              to keep the context small.
            - Success: a normal result with the tool's output.

        Edge cases:
            - Catch ``Exception``, not ``BaseException``: ``asyncio.CancelledError`` and
              ``KeyboardInterrupt`` must still stop the run.
            - Very long output: truncate here, or leave it to context management (M7)?

        Permission checks are not done here: the loop asks ``PermissionPolicy`` before
        calling ``execute``.
        """
        raise NotImplementedError("TODO(Arjun): validate args, run, wrap result")


def _validate_args(tool: Tool[Any], raw: dict[str, Any]) -> BaseModel:
    """Validate raw arguments against ``tool.args_model`` (helper for ``execute``).

    Raises:
        pydantic.ValidationError: if the arguments do not match.
    """
    raise NotImplementedError("TODO(Arjun): validate raw arguments")
