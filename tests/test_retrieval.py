from retrieval.bm25 import BM25Index, tokenize
from retrieval.fusion import rrf
from retrieval.hybrid import HybridRetriever
from retrieval.rerank import NoopReranker


def _chunk(id_, text):
    return {"id": id_, "text": text, "metadata": {"title": id_, "section": "", "url": id_,
                                                  "doc_id": id_, "chunk_index": 0}}


CHUNKS = [
    _chunk("security", "Report a security incident to the security team in the incident channel."),
    _chunk("harassment", "Reporting a physical threat or harassment to the People team."),
    _chunk("pto", "Paid time off and vacation policy for team members."),
    _chunk("password", "Use 1Password as the password manager for all credentials."),
]


# --- BM25 ---------------------------------------------------------------------------

def test_tokenize_drops_stopwords_keeps_terms():
    assert tokenize("How do I review the vault?") == ["review", "vault"]


def test_tokenize_splits_mixed_tokens():
    assert tokenize("1Password") == ["1password", "password"]
    assert tokenize("re-hire") == ["re-hire", "re", "hire"]


def test_bm25_ranks_rare_exact_terms_first():
    idx = BM25Index(CHUNKS)
    assert idx.search("security incident", k=2)[0]["id"] == "security"
    assert idx.search("1Password", k=1)[0]["id"] == "password"
    assert idx.search("which password manager", k=1)[0]["id"] == "password"


def test_bm25_no_match_returns_nothing():
    idx = BM25Index(CHUNKS)
    assert idx.search("kubernetes") == []
    assert idx.search("the and of") == []  # only stopwords
    assert BM25Index([]).search("anything") == []


# --- RRF ----------------------------------------------------------------------------

def test_rrf_rewards_agreement_between_lists():
    a, b, c = _chunk("a", ""), _chunk("b", ""), _chunk("c", "")
    # "a" is #1 in one list only; "b" is #2 in both -> agreement wins
    fused = rrf([[a, b], [c, b]])
    assert fused[0]["id"] == "b"
    assert abs(fused[0]["score"] - (2 / 62)) < 1e-9


def test_rrf_dedupes_and_limits():
    a, b = _chunk("a", ""), _chunk("b", "")
    fused = rrf([[a, b], [a]], top_n=1)
    assert [r["id"] for r in fused] == ["a"]


# --- Hybrid -------------------------------------------------------------------------

class FakeVector:
    """Pretends to be the vector store; returns the 'semantically similar' harassment chunk first,
    reproducing the Phase 2 miss on 'report a security incident'."""

    def query(self, text, k=5):
        order = ["harassment", "pto", "security", "password"]
        by_id = {c["id"]: c for c in CHUNKS}
        return [{**by_id[i], "score": 0.5} for i in order][:k]


def test_hybrid_fixes_vector_only_miss():
    retriever = HybridRetriever(FakeVector(), BM25Index(CHUNKS), NoopReranker())
    assert retriever.retrieve("security incident", k=1)[0]["id"] == "security"

    vector_only = HybridRetriever(FakeVector(), BM25Index(CHUNKS), mode="vector")
    assert vector_only.retrieve("security incident", k=1)[0]["id"] == "harassment"


class KeywordReranker:
    """Scores a chunk 1.0 if the query's last word appears in it, else 0.0."""

    def rerank(self, query, candidates, k):
        word = query.lower().split()[-1]
        scored = [{**c, "score": float(word in c["text"].lower())} for c in candidates]
        return sorted(scored, key=lambda c: c["score"], reverse=True)[:k]


def test_retrieve_multi_keeps_best_score_across_phrasings():
    # Against the original question ("... values") the password chunk scores 0. Against the
    # rewrite ("... 1password") it scores 1, so it must survive into the results.
    retriever = HybridRetriever(FakeVector(), BM25Index(CHUNKS), KeywordReranker())
    top = retriever.retrieve_multi(["company values", "tool 1password"], k=1)
    assert top[0]["id"] == "password"
    assert top[0]["score"] == 1.0


def test_retrieve_multi_dedupes_queries_and_results():
    retriever = HybridRetriever(FakeVector(), BM25Index(CHUNKS), KeywordReranker())
    results = retriever.retrieve_multi(["security incident", "security incident ", ""], k=10)
    ids = [r["id"] for r in results]
    assert len(ids) == len(set(ids))


class ReverseReranker:
    def rerank(self, query, candidates, k):
        return list(reversed(candidates))[:k]


def test_reranker_controls_final_order():
    retriever = HybridRetriever(FakeVector(), BM25Index(CHUNKS), ReverseReranker())
    plain = HybridRetriever(FakeVector(), BM25Index(CHUNKS), NoopReranker())
    q = "security incident"
    assert retriever.retrieve(q, k=4) == list(reversed(plain.retrieve(q, k=4)))
