"""Reciprocal Rank Fusion: merge ranked lists by position, not by raw score."""

from __future__ import annotations


def rrf(result_lists: list[list[dict]], k: int = 60, top_n: int | None = None) -> list[dict]:
    """score(chunk) = sum over lists of 1 / (k + rank), rank starting at 1.

    BM25 and cosine scores live on different scales, so we only use each chunk's position.
    Chunks that several retrievers agree on rise to the top.
    """
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            scores[item["id"]] = scores.get(item["id"], 0.0) + 1.0 / (k + rank)
            items.setdefault(item["id"], item)
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)[:top_n]
    return [{**items[i], "score": scores[i]} for i in ordered]
