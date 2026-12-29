"""The code-search MCP server and its command line.

    harness-code-search serve --repo PATH    # MCP over stdio (what an MCP client starts)
    harness-code-search index --repo PATH    # build or refresh the index, print counts
    harness-code-search query --repo PATH "how are leases renewed"   # try a search
    harness-code-search eval --repo PATH evals/retrieval/gfs.json   # recall@k and MRR

stdout belongs to the protocol in ``serve``; logs go to stderr.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, get_args

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from code_search.embeddings import Embedder, FastEmbedder, HashEmbedder
from code_search.evaluate import evaluate, format_results, load_eval_set
from code_search.index import DEFAULT_INDEX_DIR, open_index
from code_search.search import MAX_K, Searcher, SearchHit, SearchMode

log = logging.getLogger("code_search")

MAX_HIT_LINES = 40
"""Lines of each hit shown in a result; the agent can read_file the rest."""

SEARCH_DESCRIPTION = (
    "Search this repository's code by meaning and by exact words or identifiers. "
    "Returns the most relevant functions, types and other pieces of code, each with a "
    "path:start-end citation. Use it to find where something is implemented or used "
    "before reading whole files. It takes plain words or identifiers, not a regex or a "
    "path: for exact patterns, use grep."
)
DEFAULT_K = 5
"""On the GFS eval, recall@5 equals recall@10 (D-59), and each hit costs context."""


def format_hits(hits: Sequence[SearchHit], *, max_lines: int = MAX_HIT_LINES) -> str:
    """Numbered hits, each a header line (citation, kind and name) and the code. A chunk
    longer than ``max_lines`` is cut, with a note saying how many lines were left out."""
    if not hits:
        return "No matches."
    parts = []
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        label = f"{chunk.kind} {chunk.name}".strip()
        lines = chunk.text.split("\n")
        shown = "\n".join(lines[:max_lines])
        if len(lines) > max_lines:
            shown += f"\n... ({len(lines) - max_lines} more lines)"
        parts.append(f"{number}. {chunk.citation} ({label})\n{shown}")
    return "\n\n".join(parts)


class IndexNotReady(Exception):
    """Search was called before the background build finished (or after it failed)."""


class BackgroundSearcher:
    """Builds the index on a thread, so the server can answer the MCP handshake at once:
    a first-time build of a real repo takes minutes on a CPU (D-58)."""

    def __init__(self, build: Callable[[], Searcher]) -> None:
        self._build = build
        self._searcher: Searcher | None = None
        self._error: Exception | None = None
        self._started = time.monotonic()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name="code-search-index", daemon=True)

    def start(self) -> BackgroundSearcher:
        self._started = time.monotonic()
        self._thread.start()
        return self

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def search(self, query: str, *, k: int = 5, mode: SearchMode = "hybrid") -> list[SearchHit]:
        if self._searcher is not None:
            return self._searcher.search(query, k=k, mode=mode)
        if self._error is not None:
            raise IndexNotReady(f"building the search index failed: {self._error}")
        elapsed = time.monotonic() - self._started
        raise IndexNotReady(
            f"the search index is still being built ({elapsed:.0f} s so far); "
            "try again in a minute, or use grep meanwhile"
        )

    def _run(self) -> None:
        try:
            self._searcher = self._build()
        except Exception as exc:
            log.exception("building the index failed")
            self._error = exc
        finally:
            self._done.set()


def build_server(searcher: Searcher | BackgroundSearcher) -> MCPServer:
    server = MCPServer("code-search", version="0.1.0", log_level="WARNING")

    @server.tool(description=SEARCH_DESCRIPTION)
    def search_code(
        query: Annotated[str, Field(description="what to find, in plain words or identifiers")],
        k: Annotated[int, Field(description=f"number of results, 1 to {MAX_K}")] = DEFAULT_K,
    ) -> str:
        try:
            hits = searcher.search(query, k=k)
        except (ValueError, IndexNotReady) as exc:  # only ToolError's text reaches the model
            raise ToolError(str(exc)) from None
        return format_hits(hits)

    return server


def make_embedder(kind: str) -> Embedder:
    return HashEmbedder() if kind == "hash" else FastEmbedder()


def load_searcher(repo: Path, embedder: Embedder, index_dir: Path) -> Searcher:
    started = time.monotonic()
    index, stats = open_index(repo, embedder, base=index_dir)
    log.info(
        "index of %s: %d file(s), %d chunk(s), %d reused file(s), %d chunk(s) embedded, %.1f s",
        repo,
        stats.files,
        stats.chunks,
        stats.reused_files,
        stats.embedded_chunks,
        time.monotonic() - started,
    )
    return Searcher(index, embedder)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )
    repo = Path(args.repo)
    if not repo.is_dir():
        print(f"error: not a directory: {repo}", file=sys.stderr)
        return 2
    embedder = make_embedder(args.embedder)

    if args.command == "index":
        started = time.monotonic()
        _, stats = open_index(repo, embedder, base=args.index_dir)
        print(
            f"{stats.files} file(s), {stats.chunks} chunk(s); {stats.reused_files} file(s) "
            f"unchanged, {stats.embedded_chunks} chunk(s) embedded "
            f"in {time.monotonic() - started:.1f} s"
        )
        return 0

    if args.command == "serve":
        background = BackgroundSearcher(lambda: load_searcher(repo, embedder, args.index_dir))
        build_server(background.start()).run("stdio")
        return 0
    searcher = load_searcher(repo, embedder, args.index_dir)
    if args.command == "query":
        print(format_hits(searcher.search(args.text, k=args.k, mode=args.mode)))
        return 0
    if args.command == "eval":
        eval_set = load_eval_set(Path(args.queries))
        try:
            results = evaluate(searcher, eval_set)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(format_results(results, queries=len(eval_set.queries)))
    return 0


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", default=".", help="repository to index (default: .)")
    common.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help=f"where indexes are kept (default: {DEFAULT_INDEX_DIR})",
    )
    common.add_argument(
        "--embedder",
        choices=["fastembed", "hash"],
        default="fastembed",
        help="fastembed (bge-small, the default) or hash (no model; for tests)",
    )
    common.add_argument("-v", "--verbose", action="store_true", help="log progress to stderr")

    parser = argparse.ArgumentParser(
        prog="harness-code-search", description="Code-search MCP server."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", parents=[common], help="serve search over MCP on stdin/stdout")
    sub.add_parser("index", parents=[common], help="build or refresh the index")
    query = sub.add_parser("query", parents=[common], help="run one search and print it")
    query.add_argument("text", help="what to search for")
    query.add_argument("-k", type=int, default=DEFAULT_K, help=f"number of results (max {MAX_K})")
    query.add_argument("--mode", choices=get_args(SearchMode), default="hybrid")
    evaluation = sub.add_parser(
        "eval", parents=[common], help="score every search mode on queries with known answers"
    )
    evaluation.add_argument("queries", help="eval set JSON, e.g. evals/retrieval/gfs.json")
    return parser


if __name__ == "__main__":
    sys.exit(main())
