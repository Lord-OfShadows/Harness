"""Command-line entry point: ``harness chat`` and ``harness run``.

Argument parsing, logging setup, error-to-exit-code mapping, building the client and
the chat REPL are implemented. Rendering events, the stdin approver and ``run_task`` are
Claude Code's to write once Arjun has decided the event fields and written
``ToolRegistry``, ``PermissionPolicy`` and ``AgentCore.run_loop``.

The CLI is one of two front-ends over the agent core (the API in M10 is the other). It
owns everything terminal-related: printing events and asking the user for approval.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from harness.agent.events import Event
from harness.config import Settings, load_settings
from harness.errors import ConfigError, HarnessError, ModelError
from harness.models.base import ModelClient
from harness.tools.permissions import PermissionPolicy
from harness.tools.registry import ToolRegistry
from harness.types import Message, ModelResponse, StopReason, ToolCall, Usage

log = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2


def build_client(settings: Settings) -> ModelClient:
    """The client for ``settings.provider``, wrapped with retries (D-3).

    Gemini also gets the free-tier rate limiter (D-18). Ollama runs locally with no
    quota, so it gets retries only. Adapters are imported inside each branch so
    ``harness --help`` stays fast and Ollama users never import google-genai.
    """
    from harness.models.ratelimit import RateLimitedClient, RateLimiter
    from harness.models.retry import RetryPolicy

    policy = RetryPolicy()
    if settings.provider == "gemini":
        from harness.models.gemini import GeminiClient

        if settings.gemini_api_key is None or settings.gemini_model is None:
            raise ConfigError("provider=gemini needs GEMINI_API_KEY and GEMINI_MODEL")
        limiter = RateLimiter(settings.gemini_rpm, settings.gemini_tpm, settings.gemini_rpd)
        gemini = GeminiClient(settings.gemini_api_key, settings.gemini_model)
        return RateLimitedClient(gemini, limiter, policy)
    if settings.provider == "ollama":
        from harness.models.ollama import OllamaClient

        if settings.ollama_model is None:
            raise ConfigError("provider=ollama needs OLLAMA_MODEL")
        ollama = OllamaClient(settings.ollama_host, settings.ollama_model)
        return RateLimitedClient(ollama, None, policy)
    raise ConfigError(f"unknown provider {settings.provider!r}")


QUIT_COMMANDS = {"/exit", "/quit"}

ReadFn = Callable[[str], str]


async def run_chat(
    client: ModelClient,
    *,
    read: ReadFn = input,
    out: TextIO | None = None,
) -> None:
    """Chat with the model until ``/exit``, ``/quit``, EOF or Ctrl-C, then print the
    session's token usage.

    The whole history is sent every turn (the API is stateless). No tools in M1. A
    ``ModelError`` is printed and the failed user turn is dropped, so the session goes
    on. ``read`` and ``out`` are injectable for tests.
    """
    stream = out if out is not None else sys.stdout
    history: list[Message] = []
    total = Usage()
    print(f"Chatting with {client.name}. /exit to quit.", file=stream)
    try:
        while True:
            try:
                line = read("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print(file=stream)
                break
            if not line:
                continue
            if line in QUIT_COMMANDS:
                break
            history.append(Message(role="user", content=line))
            try:
                response = await client.generate(history)
            except ModelError as exc:
                history.pop()
                print(f"error: {exc}", file=stream)
                continue
            history.append(response.message)
            total = total + response.usage
            print(_format_reply(response), file=stream)
    finally:
        print(f"tokens used: {_format_usage(total)}", file=stream)


def _format_reply(response: ModelResponse) -> str:
    text = response.text or ""
    if response.stop_reason is StopReason.BLOCKED:
        return (text + "\n" if text else "") + "[reply blocked by the provider]"
    if response.stop_reason is StopReason.MAX_TOKENS:
        return text + "\n[reply cut off: output token limit reached]"
    return text or "[empty reply]"


def _format_usage(usage: Usage) -> str:
    def show(n: int | None) -> str:
        return "?" if n is None else f"{n:,}"

    parts = [f"in {show(usage.input_tokens)}", f"out {show(usage.output_tokens)}"]
    if usage.thinking_tokens is not None:
        parts.append(f"thinking {show(usage.thinking_tokens)}")
    return ", ".join(parts)


async def _chat_and_close(client: ModelClient) -> None:
    try:
        await run_chat(client)
    finally:
        await client.aclose()


def render_event(event: Event, out: TextIO = sys.stdout) -> None:
    """Print one agent event to ``out`` in a short, human-readable form.

    ``run_task`` calls it for each event it pulls from ``AgentCore.run_loop``. ``out``
    is a parameter so tests can pass an ``io.StringIO`` and check what was printed.

    Behaviour (one or a few lines per event; suggested format):
        - ``StepStarted``: ``-- step N --``.
        - ``ModelText``: the model's text.
        - ``ToolCallRequested``: ``-> read_file(path="src/x.py")``.
        - ``PermissionRequired``: the reason the policy asks; ``StdinApprover`` then
          prompts.
        - ``ToolFinished``: ``<- ok (123 chars)`` or ``<- error: <message>``. Do not
          print whole file contents; show a short preview.
        - ``Done``: the stop reason, the final answer and total token usage.
        - ``Error``: the error message and token usage so far.

    Edge cases:
        - Use ``match event:`` with one ``case`` per class. Add a final ``case _`` that
          fails loudly (or ``typing.assert_never``) so a new event type is not silently
          ignored.
        - Long single-line values (huge arguments): truncate for display.
    """
    raise NotImplementedError("TODO(Claude Code): after the event fields are decided")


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
        raise NotImplementedError("TODO(Claude Code): prompt on stdin")


def build_registry(root: Path) -> ToolRegistry:
    """Create a registry with the built-in tools (``read_file``, ``list_dir``) bound to
    ``root``."""
    raise NotImplementedError("TODO(Claude Code): after ToolRegistry exists")


def build_policy() -> PermissionPolicy:
    """The CLI's default policy: reading tools are ``Verdict.ALLOW``, everything else
    ``Verdict.ASK``.

    Later this could come from a config file.
    """
    raise NotImplementedError("TODO(Claude Code): after PermissionPolicy exists")


async def run_task(task: str, client: ModelClient, root: Path) -> None:
    """Run the agent on ``task`` in ``root`` and print its events as they arrive.

    Build an ``AgentCore`` from ``client``, ``build_registry(root)``, ``build_policy()``
    and ``StdinApprover()``, and ``render_event`` each event from
    ``async for event in core.run_loop(task)``. Import ``AgentCore`` inside this function
    to keep ``harness chat`` start-up light.
    """
    raise NotImplementedError("TODO(Claude Code): after AgentCore.run_loop exists")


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
            asyncio.run(_chat_and_close(client))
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
