"""Command-line entry point: ``harness chat`` (later also ``harness run``).

Argument parsing, logging setup and error-to-exit-code mapping are wired up here.
Building the client and the chat loop itself are left as stubs.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from harness.config import Settings, load_settings
from harness.errors import ConfigError, HarnessError
from harness.models.base import ModelClient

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
