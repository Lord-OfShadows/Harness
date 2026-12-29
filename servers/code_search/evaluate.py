"""Retrieval evals: queries with known answers, scored per search mode.

- **recall@k**: share of queries with at least one relevant chunk in the top k.
- **MRR** (mean reciprocal rank): the average of ``1 / rank`` of the first relevant chunk
  (0 when it isn't in the top ``max(ks)``). Rewards putting the answer first.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from code_search.chunking import Chunk
from code_search.search import MAX_K, Searcher, SearchMode

DEFAULT_KS = (1, 5, 10)


class EvalQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    relevant: list[str]
    """``path#name`` of each chunk that answers the query."""


class EvalSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo: str
    commit: str = ""
    note: str = ""
    queries: list[EvalQuery]


@dataclass
class ModeResult:
    mode: SearchMode
    recall: dict[int, float]
    mrr: float
    misses: list[str] = field(default_factory=list)
    """Queries with no relevant chunk in the top ``max(ks)``."""


def load_eval_set(path: Path) -> EvalSet:
    return EvalSet.model_validate_json(path.read_text(encoding="utf-8"))


def chunk_key(chunk: Chunk) -> str:
    return f"{chunk.path}#{chunk.name}"


def check_eval_set(eval_set: EvalSet, chunks: Sequence[Chunk]) -> None:
    """Raise ``ValueError`` naming every relevant key no chunk has (a typo, or the repo
    changed since the eval was written)."""
    known = {chunk_key(chunk) for chunk in chunks}
    unknown = sorted({key for q in eval_set.queries for key in q.relevant} - known)
    if unknown:
        raise ValueError("no chunk matches: " + ", ".join(unknown))


def evaluate(
    searcher: Searcher,
    eval_set: EvalSet,
    modes: Sequence[SearchMode] = ("bm25", "vector", "hybrid"),
    ks: Sequence[int] = DEFAULT_KS,
) -> list[ModeResult]:
    check_eval_set(eval_set, searcher.index.chunks)
    depth = min(max(ks), MAX_K)
    results = []
    for mode in modes:
        found_at: list[int | None] = []
        misses = []
        for item in eval_set.queries:
            hits = searcher.search(item.query, k=depth, mode=mode)
            relevant = set(item.relevant)
            rank = next(
                (r for r, hit in enumerate(hits, start=1) if chunk_key(hit.chunk) in relevant),
                None,
            )
            found_at.append(rank)
            if rank is None:
                misses.append(item.query)
        total = len(found_at) or 1
        recall = {k: sum(1 for r in found_at if r is not None and r <= k) / total for k in ks}
        mrr = sum(1 / r for r in found_at if r is not None) / total
        results.append(ModeResult(mode, recall, mrr, misses))
    return results


def format_results(results: Sequence[ModeResult], *, queries: int) -> str:
    ks = sorted(results[0].recall) if results else []
    header = "mode     " + "".join(f"  R@{k:<4}" for k in ks) + "  MRR"
    lines = [f"{queries} queries", header]
    for result in results:
        recalls = "".join(f"  {result.recall[k]:<6.2f}" for k in ks)
        lines.append(f"{result.mode:<9}{recalls}  {result.mrr:.3f}")
    for result in results:
        for miss in result.misses:
            lines.append(f"missed by {result.mode}: {miss}")
    return "\n".join(lines)
