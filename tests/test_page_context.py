from retrieval.page_context import PageSummaries


def _c(doc, idx, body):
    return {"id": f"{doc}:{idx}", "text": f"Title > Section\n\n{body}",
            "metadata": {"doc_id": doc, "chunk_index": idx}}


PAGES = [
    _c("principles", 0, "We have three principles: speed, ownership, outcomes."),
    _c("principles", 1, "Speed with quality details."),
    _c("principles", 2, "The old values are retired; they live in the principles above."),
    _c("history", 0, "History intro."),
    _c("history", 1, "Value origin stories."),
]


def test_summary_attached_once_per_page_without_header():
    ps = PageSummaries(PAGES)
    out = ps.attach([PAGES[2], PAGES[1], PAGES[4]])
    assert out[0]["page_summary"] == "We have three principles: speed, ownership, outcomes."
    assert "page_summary" not in out[1]  # same page: only the first result gets it
    assert out[2]["page_summary"] == "History intro."


def test_no_summary_when_intro_already_retrieved():
    out = PageSummaries(PAGES).attach([PAGES[2], PAGES[0]])
    assert all("page_summary" not in r for r in out)


def test_summary_is_truncated_on_a_word_boundary():
    long_page = [_c("long", 0, "word " * 300)]
    summary = PageSummaries(long_page, limit=50).attach([_c("long", 1, "x")])[0]["page_summary"]
    assert len(summary) <= 54 and summary.endswith(" ...")
    assert "wor ..." not in summary


def test_attach_does_not_mutate_inputs():
    original = dict(PAGES[2])
    PageSummaries(PAGES).attach([PAGES[2]])
    assert PAGES[2] == original
