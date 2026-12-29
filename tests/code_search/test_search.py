"""Tests for code_search.search, with the hash embedder and the sample repo."""

import math
from pathlib import Path

import numpy as np
import pytest

from code_search.chunking import chunk_file
from code_search.embeddings import HashEmbedder
from code_search.index import CodeIndex, build_index
from code_search.search import (
    MAX_K,
    Bm25,
    Searcher,
    reciprocal_rank_fusion,
    tokenize,
    vector_scores,
)


@pytest.fixture
def searcher(sample_repo: Path) -> Searcher:
    embedder = HashEmbedder()
    index, _ = build_index(sample_repo, embedder, chunker=chunk_file)
    return Searcher(index, embedder)


def test_tokenize_splits_camel_snake_and_lowercases() -> None:
    assert tokenize("chunkServerID heartbeat_interval HTTPServer lease") == [
        *("chunk", "server", "id", "chunkserverid"),
        *("heartbeat", "interval", "heartbeat_interval"),
        *("http", "server", "httpserver"),
        "lease",
    ]


def test_tokenize_drops_one_character_terms_and_punctuation() -> None:
    assert tokenize("a, b; x := crc32(f) // OK!") == ["crc", "32", "crc32", "ok"]
    assert tokenize("") == []


def test_bm25_ranks_document_with_rare_query_term_first() -> None:
    docs = [["lease", "master"], ["lease", "chunk"], ["lease", "checksum"]]
    scores = Bm25(docs).scores(["lease", "checksum"])
    assert int(np.argmax(scores)) == 2
    assert scores[0] == pytest.approx(scores[1])


def test_bm25_matches_the_formula() -> None:
    docs = [["a1", "a1", "b2"], ["b2", "c3", "c3", "c3"]]
    bm25 = Bm25(docs, k1=1.2, b=0.75)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 1 - 0.75 + 0.75 * 3 / 3.5
    assert bm25.scores(["a1"])[0] == pytest.approx(idf * 2 * 2.2 / (2 + 1.2 * norm))
    assert bm25.scores(["a1", "a1"])[0] == bm25.scores(["a1"])[0]  # distinct terms


def test_bm25_unknown_terms_score_zero() -> None:
    bm25 = Bm25([["lease"], ["chunk"]])
    assert bm25.scores(["nothing"]).tolist() == [0.0, 0.0]
    assert bm25.scores([]).tolist() == [0.0, 0.0]


def test_bm25_longer_document_scores_lower_for_same_term_count() -> None:
    scores = Bm25([["lease", "x1"], ["lease", "x2", "x3", "x4", "x5", "x6"]]).scores(["lease"])
    assert scores[0] > scores[1] > 0


def test_bm25_empty_corpus_returns_empty_scores() -> None:
    assert Bm25([]).scores(["lease"]).shape == (0,)
    assert Bm25([[]]).scores(["lease"]).tolist() == [0.0]


def test_vector_scores_are_dot_products_of_unit_vectors() -> None:
    matrix = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    query = np.array([1, 0], dtype=np.float32)
    assert vector_scores(query, matrix).tolist() == pytest.approx([1.0, 0.6, 0.0])
    assert vector_scores(query, np.zeros((0, 2), dtype=np.float32)).shape == (0,)


def test_rrf_rewards_documents_ranked_well_in_both_lists() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]], k=60)
    assert fused[0][0] == 2  # 2nd in both beats 1st in one
    assert dict(fused)[2] == pytest.approx(2 / 62)


def test_rrf_includes_documents_from_only_one_list_and_breaks_ties_by_index() -> None:
    fused = reciprocal_rank_fusion([[5, 7], [4, 8]])
    assert [index for index, _ in fused] == [4, 5, 7, 8]
    assert reciprocal_rank_fusion([]) == []


def test_search_bm25_mode_finds_exact_identifier(searcher: Searcher) -> None:
    hits = searcher.search("ErrCorrupt", mode="bm25")
    assert hits[0].chunk.name == "ErrCorrupt"
    assert all(hit.score > 0 for hit in hits)


def test_search_vector_mode_ranks_by_similarity(searcher: Searcher) -> None:
    hits = searcher.search("lease renew expires primary", mode="vector", k=5)
    assert hits[0].chunk.path == "master/lease.go"
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_hybrid_is_rrf_of_bm25_and_vector_rankings(searcher: Searcher) -> None:
    query = "read chunk and verify checksum"
    position = {c.citation: i for i, c in enumerate(searcher.index.chunks)}
    bm25 = [position[h.chunk.citation] for h in searcher.search(query, k=MAX_K, mode="bm25")]
    vector = [position[h.chunk.citation] for h in searcher.search(query, k=MAX_K, mode="vector")]
    expected = reciprocal_rank_fusion([bm25, vector])[:3]  # fewer chunks than MAX_K
    hits = searcher.search(query, k=3)
    assert [(position[h.chunk.citation], h.score) for h in hits] == expected


def test_search_clamps_k_and_rejects_empty_query(searcher: Searcher) -> None:
    assert len(searcher.search("lease", k=0)) == 1
    assert len(searcher.search("lease", k=1000, mode="vector")) == min(
        MAX_K, len(searcher.index.chunks)
    )
    with pytest.raises(ValueError, match="empty"):
        searcher.search("   ")


def test_search_on_empty_index_returns_nothing() -> None:
    embedder = HashEmbedder()
    empty = CodeIndex(Path("."), embedder.name, [], np.zeros((0, embedder.dim), np.float32))
    assert Searcher(empty, embedder).search("lease") == []
