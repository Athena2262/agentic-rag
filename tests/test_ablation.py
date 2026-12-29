import numpy as np

from eval.ablation import (
    BASELINE,
    EXPERIMENTS,
    InMemoryVectorStore,
    cached_vectors,
    format_table,
)
from retrieval.bm25 import BM25Index
from retrieval.hybrid import HybridRetriever


def _chunk(i, doc):
    return {"id": f"c{i}", "text": f"text {i}", "metadata": {"doc_id": doc, "title": doc}}


def test_vector_store_returns_most_similar_first():
    chunks = [_chunk(0, "a"), _chunk(1, "b"), _chunk(2, "c")]
    vectors = np.array([[1, 0], [0, 1], [0.7, 0.7]], dtype=np.float32)
    store = InMemoryVectorStore(chunks, vectors, lambda q: np.array([0.0, 2.0]))
    hits = store.query("anything", k=2)
    assert [h["id"] for h in hits] == ["c1", "c2"]
    assert hits[0]["score"] > hits[1]["score"]


def test_vector_store_needs_one_vector_per_chunk():
    import pytest

    with pytest.raises(ValueError):
        InMemoryVectorStore([_chunk(0, "a")], np.zeros((2, 2)), lambda q: np.zeros(2))


def test_each_experiment_changes_one_thing_from_the_baseline():
    fields = ["max_chars", "embedder", "mode", "reranker", "rrf_k"]
    for exp in EXPERIMENTS[1:]:
        changed = [f for f in fields if getattr(exp, f) != getattr(BASELINE, f)]
        # components / rrf_k-without-reranker runs switch the reranker off as well
        assert 1 <= len(changed) <= 2, exp
    assert len({e.name for e in EXPERIMENTS}) == len(EXPERIMENTS)


def test_cached_vectors_embeds_only_once(tmp_path):
    calls = []

    class Fake:
        def embed_documents(self, texts):
            calls.append(len(texts))
            return np.ones((len(texts), 3), dtype=np.float32)

    texts = ["a", "b"]
    first = cached_vectors(texts, Fake(), tmp_path / "x")
    second = cached_vectors(texts, Fake(), tmp_path / "x")
    assert calls == [2] and np.array_equal(first, second)
    cached_vectors(["a", "changed"], Fake(), tmp_path / "x")
    assert calls == [2, 2]  # different texts -> embedded again


def test_rrf_k_is_passed_to_fusion():
    chunks = [_chunk(i, f"d{i}") for i in range(3)]

    class Vec:
        def query(self, text, k=5):
            return [chunks[0], chunks[1], chunks[2]][:k]

    r = HybridRetriever(Vec(), BM25Index(chunks), mode="vector", rrf_k=1)
    top = r.retrieve("text", k=1)
    assert top[0]["score"] == 1 / (1 + 1)


def test_format_table_shows_change_from_baseline():
    def row(exp, hit):
        return {"experiment": exp, "n_chunks": 10, "retrieval_hit": hit,
                "retrieval_recall": 0.5, "retrieval_mrr": 0.5}

    text = format_table([row(BASELINE, 0.9), row(EXPERIMENTS[1], 0.8)])
    assert "-0.100" in text and "(same)" in text
