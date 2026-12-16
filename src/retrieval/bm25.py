"""BM25 keyword index over the same chunks that live in the vector store."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")

# Very common words carry no signal for BM25; dropping them keeps scores focused.
STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i if in is it its my of on
    or our should so that the their there this to we what when where which who why will with
    you your""".split()
)


_SUBPART = re.compile(r"[a-z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, plus the parts of mixed tokens so that "1Password" also
    matches "password" and "re-hire" also matches "hire"."""
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if tok not in STOPWORDS:
            out.append(tok)
        parts = _SUBPART.findall(tok)
        if len(parts) > 1:
            out += [p for p in parts if len(p) > 1 and p not in STOPWORDS]
    return out


class BM25Index:
    def __init__(self, chunks: list[dict]):
        """chunks: dicts with id, text, metadata (the shape ChromaStore.all_chunks returns)."""
        self._chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks]) if chunks else None

    def search(self, query: str, k: int = 20) -> list[dict]:
        tokens = tokenize(query)
        if not self._bm25 or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**self._chunks[i], "score": float(scores[i])} for i in top if scores[i] > 0]
