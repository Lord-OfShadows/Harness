"""Tests for code_search.server, including the real server process over MCP."""

import asyncio
import os
import sys
import threading
from pathlib import Path

import pytest

from code_search import index as index_module
from code_search.chunking import Chunk
from code_search.embeddings import HashEmbedder
from code_search.index import build_index
from code_search.search import Searcher, SearchHit
from code_search.server import BackgroundSearcher, IndexNotReady, format_hits, main
from harness.mcp.client import McpClient
from harness.mcp.tool import McpTool
from harness.mcp.transport import StdioTransport
from tests.code_search.conftest import whole_file_chunker


def hit(path: str, start: int, text: str, *, kind: str = "function", name: str = "") -> SearchHit:
    lines = text.count("\n") + 1
    chunk = Chunk(
        path=path, start_line=start, end_line=start + lines - 1, kind=kind, name=name, text=text
    )
    return SearchHit(chunk=chunk, score=1.0)


def test_format_hits_numbers_hits_with_citations() -> None:
    out = format_hits(
        [
            hit(
                "master/lease.go",
                20,
                "func (l *Lease) Renew() {\n}",
                kind="method",
                name="Lease.Renew",
            ),
            hit("README.md", 1, "# minigfs", kind="window"),
        ]
    )
    assert out == (
        "1. master/lease.go:20-21 (method Lease.Renew)\nfunc (l *Lease) Renew() {\n}\n\n"
        "2. README.md:1-1 (window)\n# minigfs"
    )


def test_format_hits_cuts_long_chunks_and_says_so() -> None:
    text = "\n".join(f"line {i}" for i in range(1, 51))
    out = format_hits([hit("a.go", 1, text)], max_lines=10)
    assert "line 10\n... (40 more lines)" in out
    assert "line 11" not in out


def test_format_hits_with_no_hits() -> None:
    assert format_hits([]) == "No matches."


def test_main_rejects_missing_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["index", "--repo", str(tmp_path / "nope")]) == 2
    assert "not a directory" in capsys.readouterr().err


def test_index_command_builds_then_reuses(
    sample_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(index_module, "chunk_file", whole_file_chunker)
    args = [
        "index",
        "--repo",
        str(sample_repo),
        "--index-dir",
        str(tmp_path / "idx"),
        "--embedder",
        "hash",
    ]
    assert main(args) == 0
    assert (
        "5 file(s), 5 chunk(s); 0 file(s) unchanged, 5 chunk(s) embedded" in capsys.readouterr().out
    )
    assert main(args) == 0
    assert "5 file(s) unchanged, 0 chunk(s) embedded" in capsys.readouterr().out


def test_query_command_prints_hits_with_citations(
    sample_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["query", "--repo", str(sample_repo), "--index-dir", str(tmp_path / "idx")]
    assert main([*args, "--embedder", "hash", "--mode", "bm25", "-k", "2", "ErrCorrupt"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1. chunkserver/store.go:8-9 (var ErrCorrupt)\n")
    assert "\n\n2. " in out


def server_env() -> dict[str, str]:
    keep = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "HOME", "USERPROFILE")
    return {name: os.environ[name] for name in keep if name in os.environ}


async def test_search_code_over_mcp_returns_citations(sample_repo: Path, tmp_path: Path) -> None:
    """The real server process, driven by Harness's own MCP client and tool adapter."""
    args = ["-m", "code_search.server", "serve", "--repo", str(sample_repo)]
    args += ["--index-dir", str(tmp_path / "idx"), "--embedder", "hash"]
    client = McpClient("code", StdioTransport(sys.executable, args, env=server_env()))
    await client.connect()
    try:
        tools = await client.list_tools()
        assert [t.name for t in tools] == ["search_code"]
        assert tools[0].input_schema["required"] == ["query"]
        tool = McpTool(client, tools[0])
        assert tool.name == "code__search_code"
        for _ in range(100):  # the index is built in the background
            result = await client.call_tool("search_code", {"query": "Lease Renew", "k": 2})
            if "still being built" not in result.text:
                break
            await asyncio.sleep(0.1)
        assert not result.is_error
        assert result.text.startswith("1. master/lease.go:")
        empty = await client.call_tool("search_code", {"query": " "})
        assert empty.is_error and "query is empty" in empty.text
    finally:
        await client.close()


def test_background_searcher_says_when_not_ready_then_searches(sample_repo: Path) -> None:
    release = threading.Event()
    embedder = HashEmbedder()

    def build() -> Searcher:
        release.wait(5)
        index, _ = build_index(sample_repo, embedder, chunker=whole_file_chunker)
        return Searcher(index, embedder)

    background = BackgroundSearcher(build).start()
    with pytest.raises(IndexNotReady, match="still being built"):
        background.search("lease")
    release.set()
    assert background.wait(5)
    assert background.search("lease", k=1)[0].chunk.path == "master/lease.go"


def test_background_searcher_reports_a_failed_build() -> None:
    def build() -> Searcher:
        raise OSError("disk full")

    background = BackgroundSearcher(build).start()
    assert background.wait(5)
    with pytest.raises(IndexNotReady, match="failed: disk full"):
        background.search("lease")


def test_eval_command_prints_a_table(
    sample_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    queries = tmp_path / "eval.json"
    queries.write_text(
        '{"repo": "sample", "queries": ['
        '{"query": "ErrCorrupt", "relevant": ["chunkserver/store.go#ErrCorrupt"]}]}'
    )
    args = ["eval", "--repo", str(sample_repo), "--index-dir", str(tmp_path / "idx")]
    assert main([*args, "--embedder", "hash", str(queries)]) == 0
    out = capsys.readouterr().out
    assert "1 queries" in out
    assert "bm25       1.00    1.00    1.00    1.000" in out
