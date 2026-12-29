"""Tests for code_search.embeddings."""

import os

import numpy as np
import pytest

from code_search.embeddings import FastEmbedder, HashEmbedder


def test_hash_embedder_shapes_and_unit_length() -> None:
    embedder = HashEmbedder(dim=32)
    vectors = embedder.embed_documents(["lease renew", "chunk checksum"])
    assert vectors.shape == (2, 32)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert embedder.embed_query("lease").shape == (32,)
    assert embedder.embed_documents([]).shape == (0, 32)


def test_hash_embedder_is_deterministic_and_text_without_words_is_zero() -> None:
    embedder = HashEmbedder()
    assert np.array_equal(embedder.embed_query("Lease"), embedder.embed_query("lease"))
    assert not np.isnan(embedder.embed_query("!!!")).any()
    assert np.linalg.norm(embedder.embed_query("!!!")) == 0


def test_hash_embedder_shared_words_score_higher() -> None:
    embedder = HashEmbedder()
    query = embedder.embed_query("renew the lease")
    docs = embedder.embed_documents(["func Renew extends the lease", "ReadChunk checksum"])
    scores = docs @ query
    assert scores[0] > scores[1]


def test_embedder_names_identify_the_model() -> None:
    assert HashEmbedder(16).name == "hash:16"
    assert FastEmbedder().name == "fastembed:BAAI/bge-small-en-v1.5"


@pytest.mark.skipif(
    os.environ.get("HARNESS_SLOW_TESTS") != "1",
    reason="downloads bge-small (~70 MB); set HARNESS_SLOW_TESTS=1",
)
def test_fastembed_bge_small_finds_the_related_text(tmp_path: object) -> None:
    embedder = FastEmbedder()
    docs = embedder.embed_documents(
        ["func (l *Lease) Renew() extends a primary's lease", "func ReadChunk verifies a CRC"]
    )
    assert docs.shape == (2, 384)
    query = embedder.embed_query("how does a primary keep its lease")
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    assert (docs @ query)[0] > (docs @ query)[1]
