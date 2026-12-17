"""Deterministic metrics: no LLM involved, so they are cheap, repeatable and unbiased."""

from __future__ import annotations

import re

EXPECTED_ROUTE = {"docs": "docs", "unanswerable": "docs", "sql": "sql", "clarify": "clarify"}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("*", "")).lower()


def keyword_hit(answer: str, must_include: list[str]) -> float | None:
    """Share of required key facts (numbers, names) present in the answer."""
    if not must_include:
        return None
    ans = _norm(answer)
    return sum(_norm(k) in ans for k in must_include) / len(must_include)


def route_correct(category: str, route: str) -> bool:
    return EXPECTED_ROUTE[category] == route


def retrieval_scores(retrieved_doc_ids: list[str], expected_docs: list[str]) -> dict | None:
    """Did search find the page(s) that answer the question?

    hit:    at least one expected page is among the retrieved chunks
    recall: share of expected pages found
    mrr:    1 / rank of the first chunk from an expected page (rewards finding it early)
    """
    if not expected_docs:
        return None
    expected = set(expected_docs)
    found = expected & set(retrieved_doc_ids)
    first = next((i for i, d in enumerate(retrieved_doc_ids, 1) if d in expected), None)
    return {
        "hit": float(bool(found)),
        "recall": len(found) / len(expected),
        "mrr": 1.0 / first if first else 0.0,
    }
