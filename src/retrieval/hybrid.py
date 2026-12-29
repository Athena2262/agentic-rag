"""Hybrid retriever: vector + BM25 -> RRF -> rerank -> top k.

    question -+-> BM25   (top 20) --+
              +-> vector (top 20) --+-> RRF -> reranker -> top 5

The agent (Phase 4) only depends on the Retriever protocol, so this whole pipeline can be
swapped for Databricks Vector Search hybrid queries in Phase 6.
"""

from __future__ import annotations

from typing import Protocol

from retrieval.bm25 import BM25Index
from retrieval.fusion import rrf
from retrieval.page_context import PageSummaries
from retrieval.rerank import NoopReranker, Reranker


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[dict]: ...


class VectorSearch(Protocol):
    def query(self, text: str, k: int = 5) -> list[dict]: ...


class HybridRetriever:
    def __init__(
        self,
        vector: VectorSearch,
        bm25: BM25Index | None,
        reranker: Reranker | None = None,
        candidates: int = 20,
        mode: str = "hybrid",  # "hybrid" | "vector" | "bm25": handy for comparisons
        pages: PageSummaries | None = None,
        rrf_k: int = 60,
    ):
        """`bm25=None` with mode="vector" uses the vector source alone: Databricks Vector
        Search does its own vector + keyword fusion. `pages` supplies page intros when there
        is no local BM25 index to build them from."""
        if bm25 is None and mode != "vector":
            raise ValueError("mode must be 'vector' when no BM25 index is given")
        self.vector = vector
        self.bm25 = bm25
        self.reranker = reranker or NoopReranker()
        self.candidates = candidates
        self.mode = mode
        self.rrf_k = rrf_k  # RRF's smoothing constant; 60 is the usual default
        self.pages = pages or PageSummaries(bm25.chunks if bm25 else [])

    def _ranked_lists(self, query: str) -> list[list[dict]]:
        lists = []
        if self.mode in ("hybrid", "vector"):
            lists.append(self.vector.query(query, k=self.candidates))
        if self.mode in ("hybrid", "bm25"):
            lists.append(self.bm25.search(query, k=self.candidates))
        return lists

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        fused = rrf(self._ranked_lists(query), k=self.rrf_k, top_n=self.candidates)
        return self.reranker.rerank(query, fused, k)

    def retrieve_multi(self, queries: list[str], k: int = 5) -> list[dict]:
        """Search with several phrasings (the question plus LLM rewrites), fuse every list with
        RRF, then rerank each candidate against EVERY phrasing and keep its best score.

        Reranking only against the original question would undo the rewrites: a chunk found
        via "operating principles" scores low against "company values" if it never uses the
        word "values". Taking the max lets a chunk win on whichever phrasing fits it best.
        """
        queries = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
        lists = [lst for q in queries for lst in self._ranked_lists(q)]
        fused = rrf(lists, k=self.rrf_k, top_n=self.candidates * 2)
        best: dict[str, dict] = {}
        for q in queries:
            for item in self.reranker.rerank(q, fused, len(fused)):
                if item["id"] not in best or item["score"] > best[item["id"]]["score"]:
                    best[item["id"]] = item
        top = sorted(best.values(), key=lambda x: x["score"], reverse=True)[:k]
        return self.pages.attach(top)


def build_retriever(reranker: str = "cross-encoder", mode: str = "hybrid") -> HybridRetriever:
    """Wire up the retriever from settings: Chroma + a BM25 index built from the same chunks,
    or Databricks Vector Search when RETRIEVAL_PROVIDER=databricks."""
    from config import get_settings
    from retrieval.rerank import get_reranker

    s = get_settings()
    if s.retrieval_provider == "databricks":
        from dbx.vector_index import build_databricks_retriever

        return build_databricks_retriever(s, get_reranker(reranker))
    from ingest.embed import ChromaStore, get_embedder  # local only: not in the served model

    store = ChromaStore(s.chroma_dir, get_embedder(s.embedding_provider))
    return HybridRetriever(
        store, BM25Index(store.all_chunks()), get_reranker(reranker), mode=mode
    )
