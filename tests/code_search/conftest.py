"""Fixtures for the code-search server: a copy of a small GFS-like repo, a chunker that
doesn't need ``chunk_file``, and an embedder that counts what it embeds."""

import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from code_search.chunking import Chunk
from code_search.embeddings import HashEmbedder, Vectors

SAMPLE_REPO = Path(__file__).parent.parent / "fixtures" / "code_search_repo"
SAMPLE_FILES = [
    "README.md",
    "chunkserver/store.go",
    "client/retry.py",
    "master/heartbeat.go",
    "master/lease.go",
]
"""What ``iter_source_files`` finds in it (``go.mod`` has no indexed suffix)."""


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """A fresh copy, so tests can change files."""
    return Path(shutil.copytree(SAMPLE_REPO, tmp_path / "repo"))


def whole_file_chunker(path: str, text: str) -> list[Chunk]:
    """One chunk per non-blank file, for testing the index without ``chunk_file``."""
    if not text.strip():
        return []
    lines = text.rstrip("\n").split("\n")
    return [Chunk(path=path, start_line=1, end_line=len(lines), kind="window", text=text)]


class CountingEmbedder(HashEmbedder):
    def __init__(self, dim: int = 64) -> None:
        super().__init__(dim)
        self.embedded: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        self.embedded.extend(texts)
        return super().embed_documents(texts)
