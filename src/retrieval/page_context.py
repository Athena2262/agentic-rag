"""Page context: give each retrieved chunk a short summary of the page it came from.

A chunk is cut out of its page, so it can miss the page's key point. Example: the chunk
"Operating Principles > Acknowledging CREDIT" says the old values are retired and "live in the
principles above", but the principles themselves are in the page intro. Attaching the intro
lets the LLM see both, without the token cost of adding whole neighbouring chunks.

This is a lightweight form of parent-child ("small-to-big") retrieval: search finds small
chunks, and the LLM also gets context from the bigger unit (the page).
"""

from __future__ import annotations

SUMMARY_CHARS = 600


def _body(chunk_text: str) -> str:
    """Drop the 'Title > section' header line that chunking adds."""
    return chunk_text.split("\n\n", 1)[-1].strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + " ..."


class PageSummaries:
    """Maps doc_id -> the start of the page's first chunk (its intro)."""

    def __init__(self, chunks: list[dict], limit: int = SUMMARY_CHARS):
        first: dict[str, dict] = {}
        for c in chunks:
            doc = c["metadata"]["doc_id"]
            if doc not in first or c["metadata"]["chunk_index"] < first[doc]["metadata"][
                "chunk_index"
            ]:
                first[doc] = c
        self._intro_id = {doc: c["id"] for doc, c in first.items()}
        self._summary = {doc: _truncate(_body(c["text"]), limit) for doc, c in first.items()}

    def attach(self, results: list[dict]) -> list[dict]:
        """Add 'page_summary' to the first result from each page, unless that result is the
        page intro itself (or the intro is already among the results)."""
        present = {r["id"] for r in results}
        seen_docs: set[str] = set()
        out = []
        for r in results:
            doc = r["metadata"]["doc_id"]
            r = dict(r)
            if doc not in seen_docs and self._intro_id.get(doc) not in present:
                r["page_summary"] = self._summary.get(doc, "")
            seen_docs.add(doc)
            out.append(r)
        return out
