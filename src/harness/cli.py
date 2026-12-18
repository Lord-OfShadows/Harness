"""Command-line entry point: ``harness chat`` and ``harness run``.

Argument parsing, logging setup and error-to-exit-code mapping are wired up here.
Building the client, the chat loop, rendering events and the stdin approver are stubs.

The CLI is one of two front-ends over the agent core (the API in M10 is the other). It
owns everything terminal-related: printing events and asking the user for approval.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from harness.agent.events import Event
from harness.config import Settings, load_settings
from harness.errors import ConfigError, HarnessError
from harness.models.base import ModelClient
from harness.tools.permissions import PermissionPolicy
from harness.tools.registry import ToolRegistry
from harness.types import ToolCall

log = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2


def build_client(settings: Settings) -> ModelClient:
    """Construct the ModelClient selected by ``settings.provider``.

    Args:
        settings: Validated settings; the selected provider's fields are guaranteed
            non-``None`` by ``load_settings``.

    Returns:
        A ready-to-use client: ``GeminiClient`` or ``OllamaClient``, wrapped in
        ``RateLimitedClient`` with limits suited to the provider (Gemini free-tier limits
        are tight; Ollama runs locally, so do you need a limiter at all?).

    Edge cases:
        - Import adapters inside the branch if you want ``harness --help`` to stay fast
          and to avoid importing google-genai when using Ollama.
        - mypy cannot see that ``load_settings`` checked for ``None``; narrow explicitly.

    Raises:
        ConfigError: for a provider value it does not know (defensive; should not happen).
    """
    raise NotImplementedError("TODO(Arjun): build the client for settings.provider")


async def run_chat(client: ModelClient) -> None:
    """Interactive REPL: chat with the model until the user quits.

    Behaviour:
        - Keep a ``list[Message]`` history. On each turn read a line from stdin, append a
          user Message, call ``client.generate(history)``, print the reply, append the
          assistant Message, and accumulate ``Usage`` for a running total.
        - The API is stateless: the *whole* history is sent every turn.
        - No tools in Milestone 1: call ``generate`` without tools.

    Edge cases:
        - Empty input line: skip it, do not send it.
        - ``/exit``, ``/quit``, EOF (Ctrl-Z/Ctrl-D) or Ctrl-C: exit cleanly, print the
          session's total token usage.
        - ``input()`` blocks the event loop; consider ``await asyncio.to_thread(input, "> ")``.
        - If ``generate`` raises a ``ModelError`` (after retries), print it and keep
          the session going. Do not append the failed user turn twice on the next try.

    Raises:
        Nothing on normal exit. Unexpected (non-Harness) exceptions propagate.
    """
    raise NotImplementedError("TODO(Arjun): implement the chat REPL")


def render_event(event: Event, out: TextIO = sys.stdout) -> None:
    """Print one agent event to ``out`` in a short, human-readable form.

    ``run_task`` calls it for each event it pulls from ``run_loop``. ``out`` is a
    parameter so tests can pass an ``io.StringIO`` and check what was printed.

    Behaviour (one or a few lines per event; suggested format, adjust freely):
        - ``RunStarted``: the task and the model name.
        - ``StepStarted``: ``-- step N --``.
        - ``ModelReplied``: the model's text, if any.
        - ``ToolCallStarted``: ``-> read_file(path="src/x.py")``.
        - ``ToolCallFinished``: ``<- ok (123 chars)`` or ``<- error: <message>``. Do not
          print whole file contents; show a short preview.
        - ``RunFinished``: the stop reason, the final answer and total token usage.

    Edge cases:
        - Use ``match event:`` with one ``case`` per class. Add a final ``case _`` that
          fails loudly (or ``typing.assert_never``) so a new event type is not silently
          ignored.
        - Long single-line values (huge arguments): truncate for display.
    """
    raise NotImplementedError("TODO(Arjun): print one event")


class StdinApprover:
    """``Approver`` for the CLI: asks the user on the terminal whether a call may run."""

    async def approve(self, call: ToolCall) -> bool:
        """Show the tool name and arguments and ask ``Allow? [y/N]``.

        Behaviour:
            - ``y`` / ``yes`` (any case) means allow; anything else, including an empty
              line, means refuse. The default is the safe answer.
            - ``input()`` blocks the event loop: use ``await asyncio.to_thread(...)``.
            - EOF (Ctrl-Z / Ctrl-D) means refuse.
        """
        raise NotImplementedError("TODO(Arjun): prompt on stdin")


def build_registry(root: Path) -> ToolRegistry:
    """Create a registry with the built-in tools (``read_file``, ``list_dir``) bound to
    ``root``."""
    raise NotImplementedError("TODO(Arjun): register the built-in tools")


def build_policy() -> PermissionPolicy:
    """The CLI's default policy: reading tools are ``Verdict.ALLOW``, everything else
    ``Verdict.ASK``.

    Later this could come from a config file.
    """
    raise NotImplementedError("TODO(Arjun): build the default policy")


async def run_task(task: str, client: ModelClient, root: Path) -> None:
    """Run the agent on ``task`` in ``root`` and print its events as they arrive.

    Build ``build_registry(root)``, ``build_policy()`` and ``StdinApprover()``, pass them
    to ``harness.agent.loop.run_loop``, and ``render_event`` each event from
    ``async for event in run_loop(...)``. Import ``run_loop`` inside this function if you
    want to keep ``harness chat`` start-up light.
    """
    raise NotImplementedError("TODO(Arjun): wire the agent and run it")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness", description="A small coding agent.")
    parser.add_argument(
        "-v", "--verbose", action="count", default=0, help="-v for INFO, -vv for DEBUG"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="interactive chat with the configured model")
    chat.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        help="override MODEL_PROVIDER from the environment",
    )

    run = sub.add_parser("run", help="run the agent on a task in a repository")
    run.add_argument("task", help="what the agent should do, in plain words")
    run.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="repository the tools may read (default: current directory)",
    )
    run.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        help="override MODEL_PROVIDER from the environment",
    )
    return parser


def _setup_logging(verbosity: int) -> None:
    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, run the chosen command, and return a process exit code."""
    args = _build_parser().parse_args(argv)
    _setup_logging(args.verbose)

    try:
        if args.command == "chat":
            settings = load_settings(provider=args.provider)
            client = build_client(settings)
            asyncio.run(run_chat(client))
        elif args.command == "run":
            if not args.repo.is_dir():
                raise ConfigError(f"--repo {args.repo} is not a directory")
            settings = load_settings(provider=args.provider)
            client = build_client(settings)
            asyncio.run(run_task(args.task, client, args.repo))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except HarnessError as exc:
        log.debug("unhandled harness error", exc_info=True)
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        return EXIT_OK
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
