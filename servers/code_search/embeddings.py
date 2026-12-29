"""Text → vector. ``FastEmbedder`` runs a small ONNX model on the CPU; ``HashEmbedder`` is
a deterministic stand-in for tests (no download, no model)."""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

Vectors = NDArray[np.float32]

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MODEL_DIR = Path.home() / ".harness" / "models"
"""fastembed's own default is a temp folder, which gets cleared: then every start
downloads the model again."""


class Embedder(Protocol):
    """Turns texts into unit-length vectors, so a dot product is the cosine similarity."""

    @property
    def name(self) -> str:
        """Identifies the model; an index built with another embedder is rebuilt."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Shape ``(len(texts), dim)``; ``(0, dim)`` for no texts."""
        ...

    def embed_query(self, text: str) -> Vectors:
        """Shape ``(dim,)``. Some models embed queries differently from documents."""
        ...


class FastEmbedder:
    """A fastembed model, loaded on first use (loading takes a few seconds)."""

    def __init__(self, model: str = DEFAULT_MODEL, *, cache_dir: Path = DEFAULT_MODEL_DIR) -> None:
        self.model = model
        self.cache_dir = cache_dir
        self._model: Any = None

    @property
    def name(self) -> str:
        return f"fastembed:{self.model}"

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        model = self._load()
        if not texts:
            return np.zeros((0, self._dim()), dtype=np.float32)
        return _normalize(np.array(list(model.embed(list(texts), batch_size=32))))

    def embed_query(self, text: str) -> Vectors:
        model = self._load()
        vectors: Vectors = _normalize(np.array(list(model.query_embed(text))))
        return np.asarray(vectors[0], dtype=np.float32)

    def _load(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding  # slow import; only when needed

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(self.model, cache_dir=str(self.cache_dir))
        return self._model

    def _dim(self) -> int:
        return len(next(iter(self._load().embed(["x"]))))


class HashEmbedder:
    """Bag of words hashed into ``dim`` buckets. Texts sharing words get similar vectors,
    which is enough to test indexing and search plumbing."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    @property
    def name(self) -> str:
        return f"hash:{self.dim}"

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, zlib.crc32(word.encode()) % self.dim] += 1.0
        return _normalize(out)

    def embed_query(self, text: str) -> Vectors:
        vectors = self.embed_documents([text])
        return np.asarray(vectors[0], dtype=np.float32)


def _normalize(vectors: NDArray[Any]) -> Vectors:
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)
