"""Hybrid search over a ``CodeIndex``: BM25 (exact words and identifiers) plus vectors
(meaning), fused into one ranking with reciprocal rank fusion (D-56)."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from code_search.chunking import Chunk
from code_search.embeddings import Embedder, Vectors
from code_search.index import CodeIndex, chunk_label

SearchMode = Literal["hybrid", "bm25", "vector"]
MAX_K = 20
CANDIDATES = 50
"""How many of each ranking's best go into fusion."""
RRF_K = 60

_WORD = re.compile(r"[A-Za-z0-9_]+")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
"""Pieces of an identifier: ``HTTPServerID2`` → ``HTTP``, ``Server``, ``ID``, ``2``."""


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    """Higher is better. Only comparable within one search (RRF scores, BM25 scores and
    cosine similarities are on different scales)."""


def tokenize(text: str) -> list[str]:
    """Lowercase terms for BM25, used for both chunks and queries.

    Each word is split at underscores and case changes (``chunkServerID`` → ``chunk``,
    ``server``, ``id``); a word that splits into several parts also keeps itself whole
    (``chunkserverid``), so an exact identifier in the query matches more strongly. Terms
    of one character are dropped. No stop words or stemming (D-56).
    """
    terms: list[str] = []
    for word in _WORD.findall(text):
        parts = [p.lower() for p in _PART.findall(word)]
        terms.extend(p for p in parts if len(p) > 1)
        whole = word.strip("_").lower()
        if len(parts) > 1 and len(whole) > 1:
            terms.append(whole)
    return terms


class Bm25:
    """Okapi BM25 over pre-tokenized documents.

    For a query term t and document d::

        idf(t)      = ln(1 + (N - n(t) + 0.5) / (n(t) + 0.5))
        score(t, d) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

    A document's score sums over the query's *distinct* terms: repeating a word in the
    query doesn't count it twice.
    """

    def __init__(self, documents: Sequence[Sequence[str]], *, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.size = len(documents)
        self.lengths = np.array([len(doc) for doc in documents], dtype=np.float64)
        self.average_length = float(self.lengths.mean()) if self.size else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        """term → (document index, term frequency) for every document containing it."""
        for index, doc in enumerate(documents):
            for term, count in Counter(doc).items():
                self.postings.setdefault(term, []).append((index, count))

    def idf(self, term: str) -> float:
        n = len(self.postings.get(term, ()))
        return math.log(1 + (self.size - n + 0.5) / (n + 0.5))

    def scores(self, query: Sequence[str]) -> NDArray[np.float64]:
        scores = np.zeros(self.size, dtype=np.float64)
        if not self.size or self.average_length == 0:
            return scores
        for term in set(query):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for index, tf in postings:
                norm = 1 - self.b + self.b * self.lengths[index] / self.average_length
                scores[index] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return scores


def vector_scores(query: Vectors, matrix: Vectors) -> NDArray[np.float64]:
    """Cosine similarity of ``query`` with each row of ``matrix``; both are unit length,
    so it's a dot product."""
    if len(matrix) == 0:
        return np.zeros(0, dtype=np.float64)
    return np.asarray(matrix @ query, dtype=np.float64)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], *, k: int = RRF_K
) -> list[tuple[int, float]]:
    """Fuse rankings (document indices, best first): a document scores
    ``sum(1 / (k + rank))`` over the rankings it is in, ranks starting at 1. Best first;
    ties go to the smaller index."""
    totals: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            totals[index] = totals.get(index, 0.0) + 1.0 / (k + rank)
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))


class Searcher:
    """Answers queries over one index. BM25 runs over ``chunk_label`` (path, kind, name
    and the whole code), so a file or function name in the query counts."""

    def __init__(self, index: CodeIndex, embedder: Embedder) -> None:
        self.index = index
        self.embedder = embedder
        self.bm25 = Bm25([tokenize(chunk_label(chunk)) for chunk in index.chunks])

    def search(self, query: str, *, k: int = 5, mode: SearchMode = "hybrid") -> list[SearchHit]:
        """The best ``k`` (clamped to ``1..MAX_K``) chunks for ``query``, best first.
        ``bm25`` leaves out chunks that share no term with the query. Raises
        ``ValueError`` for an empty query."""
        if not query.strip():
            raise ValueError("query is empty")
        k = max(1, min(k, MAX_K))
        if not self.index.chunks:
            return []
        if mode == "bm25":
            return self._hits(self._bm25_ranking(query), k)
        if mode == "vector":
            return self._hits(self._vector_ranking(query), k)
        fused = reciprocal_rank_fusion(
            [
                [i for i, _ in self._bm25_ranking(query)[:CANDIDATES]],
                [i for i, _ in self._vector_ranking(query)[:CANDIDATES]],
            ]
        )
        return self._hits(fused, k)

    def _bm25_ranking(self, query: str) -> list[tuple[int, float]]:
        scores = self.bm25.scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _vector_ranking(self, query: str) -> list[tuple[int, float]]:
        scores = vector_scores(self.embedder.embed_query(query), self.index.vectors)
        order = np.argsort(-scores, kind="stable")
        return [(int(i), float(scores[i])) for i in order]

    def _hits(self, ranking: list[tuple[int, float]], k: int) -> list[SearchHit]:
        return [SearchHit(self.index.chunks[i], score) for i, score in ranking[:k]]
