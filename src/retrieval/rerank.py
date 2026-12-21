"""Rerankers re-score (question, chunk) pairs together, which is more accurate than
comparing two separately-computed vectors, but too slow to run over the whole corpus.
So we only rerank the ~20 candidates that hybrid search returns."""

from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[dict], k: int) -> list[dict]: ...


class NoopReranker:
    """Keeps the incoming order. Used to measure what the reranker adds."""

    def rerank(self, query: str, candidates: list[dict], k: int) -> list[dict]:
        return candidates[:k]


class CrossEncoderReranker:
    """ms-marco-MiniLM-L-6-v2 cross-encoder via fastembed (ONNX, CPU, no API key)."""

    MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model: str = MODEL, cache_dir: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        if cache_dir is None:
            from config import get_settings

            cache_dir = str(get_settings().reranker_cache_dir)
        self._model = TextCrossEncoder(model, cache_dir=cache_dir)

    def rerank(self, query: str, candidates: list[dict], k: int) -> list[dict]:
        if not candidates:
            return []
        scores = list(self._model.rerank(query, [c["text"] for c in candidates]))
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**candidates[i], "score": float(scores[i])} for i in order]


def get_reranker(name: str) -> Reranker:
    if name == "none":
        return NoopReranker()
    if name == "cross-encoder":
        return CrossEncoderReranker()
    raise ValueError(f"Unknown reranker: {name!r}")
