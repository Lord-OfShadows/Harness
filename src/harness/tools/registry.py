"""The tool registry: what tools exist, how the model sees them, and how they are run.

One place maps a tool name to its implementation and its ``ToolSpec``. The agent loop
asks the registry for specs (to send to the model) and hands it each ``ToolCall`` to run.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError

from harness.errors import ToolError
from harness.types import RAW_ARGUMENTS_KEY, ToolCall, ToolResult, ToolSpec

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
        schema = _strip_titles(self.args_model.model_json_schema())
        schema.pop("description", None)  # the args model's docstring; the tool has its own
        return ToolSpec(name=self.name, description=self.description, parameters=schema)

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
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        """Add a tool.

        Raises:
            ValueError: if a tool with the same name is already registered. (Silently
                replacing would hide bugs, e.g. an MCP server shadowing ``read_file``.)
        """
        if tool.name in self._tools:
            raise ValueError(f"a tool named {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any] | None:
        """Return the tool called ``name``, or ``None`` if there is none."""
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        """Specs of all registered tools, in registration order, for ``generate``."""
        return [tool.spec() for tool in self._tools.values()]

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
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(self._tools) or "none"
            return _error(call, f"unknown tool {call.name!r}; available tools: {available}")
        if RAW_ARGUMENTS_KEY in call.arguments:
            raw = call.arguments[RAW_ARGUMENTS_KEY]
            return _error(call, f"arguments for {call.name} were not valid JSON: {raw}")
        try:
            args = _validate_args(tool, dict(call.arguments))
        except ValidationError as exc:
            return _error(call, f"invalid arguments for {call.name}: {_describe(exc)}")
        try:
            output = await tool.run(args)
        except ToolError as exc:
            return _error(call, str(exc))
        except Exception:
            log.exception("tool %s raised an unexpected exception", call.name)
            return _error(call, f"internal error in {call.name}")
        return ToolResult(call_id=call.id, name=call.name, output=output)


def _validate_args(tool: Tool[Any], raw: dict[str, Any]) -> BaseModel:
    """Validate raw arguments against ``tool.args_model`` (helper for ``execute``).

    Raises:
        pydantic.ValidationError: if the arguments do not match.
    """
    args: BaseModel = tool.args_model.model_validate(raw)
    return args


def _error(call: ToolCall, message: str) -> ToolResult:
    return ToolResult(call_id=call.id, name=call.name, output=message, is_error=True)


def _describe(exc: ValidationError) -> str:
    """``path: Field required; extra: Extra inputs are not permitted`` (no URLs, no input
    echo), short enough for the model to act on."""
    parts = []
    for err in exc.errors(include_url=False, include_input=False):
        where = ".".join(str(p) for p in err["loc"]) or "arguments"
        parts.append(f"{where}: {err['msg']}")
    return "; ".join(parts)


def _strip_titles(schema: Any) -> Any:
    """Drop Pydantic's ``title`` keys: the model gains nothing from them and they cost
    tokens on every request. Keys inside ``properties`` are field names, so a field that
    is itself called ``title`` is kept."""
    if isinstance(schema, list):
        return [_strip_titles(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "title" and isinstance(value, str):
            continue
        if key in ("properties", "$defs") and isinstance(value, dict):
            out[key] = {name: _strip_titles(sub) for name, sub in value.items()}
        else:
            out[key] = _strip_titles(value)
    return out
