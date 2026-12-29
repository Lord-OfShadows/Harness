"""Tests for code_search.evaluate."""

from pathlib import Path

import pytest

from code_search.chunking import chunk_file
from code_search.embeddings import HashEmbedder
from code_search.evaluate import EvalQuery, EvalSet, evaluate, format_results, load_eval_set
from code_search.index import build_index
from code_search.search import Searcher

REPO_EVAL = Path(__file__).parents[2] / "evals" / "retrieval" / "gfs.json"


@pytest.fixture
def searcher(sample_repo: Path) -> Searcher:
    embedder = HashEmbedder()
    index, _ = build_index(sample_repo, embedder, chunker=chunk_file)
    return Searcher(index, embedder)


def test_recall_and_mrr_from_first_relevant_rank(searcher: Searcher) -> None:
    eval_set = EvalSet(
        repo="sample",
        queries=[
            EvalQuery(query="ErrCorrupt", relevant=["chunkserver/store.go#ErrCorrupt"]),
            EvalQuery(query="zzz qqq", relevant=["master/lease.go#Lease"]),
        ],
    )
    [result] = evaluate(searcher, eval_set, modes=["bm25"], ks=[1, 5])
    assert result.recall == {1: 0.5, 5: 0.5}
    assert result.mrr == 0.5
    assert result.misses == ["zzz qqq"]
    table = format_results([result], queries=2)
    assert "missed by bm25: zzz qqq" in table


def test_unknown_relevant_key_is_an_error(searcher: Searcher) -> None:
    eval_set = EvalSet(
        repo="sample", queries=[EvalQuery(query="x", relevant=["master/lease.go#Nope"])]
    )
    with pytest.raises(ValueError, match=r"master/lease\.go#Nope"):
        evaluate(searcher, eval_set)


def test_gfs_eval_set_loads() -> None:
    eval_set = load_eval_set(REPO_EVAL)
    assert len(eval_set.queries) == 24
    assert all(q.relevant for q in eval_set.queries)
