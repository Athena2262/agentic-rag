# Agentic RAG — Enterprise Knowledge Assistant

An AI agent that answers employee questions over a company knowledge base, using the
[GitLab public handbook](https://handbook.gitlab.com/) as the corpus. The agent decides
whether to **search documents**, **query structured HR data with SQL**, or **ask a clarifying
question**, and every answer cites its sources.

> Status: 🚧 in progress (Phase 4 of 6 done: the agent)

## Architecture

_Diagram coming in Phase 4._

- **Ingestion:** download handbook markdown, clean, chunk by heading, embed, store in Chroma
- **Retrieval:** hybrid search (vector + BM25) with reranking
- **Agent:** LangGraph graph with `search_docs`, `sql_query` and `ask_clarification` tools,
  plus a self-check that rewrites the query when context is insufficient
- **Evaluation:** 30-question golden set scored with MLflow (correctness, groundedness,
  retrieval relevance)
- **UI:** Streamlit chat with citations and a view of the tools the agent used
- **Databricks:** Delta tables, Vector Search, Mosaic AI Agent Framework, Model Serving

## Tech stack

Python 3.11 · uv · LangGraph · Groq (Qwen3.8 27B) · Chroma · BM25 · MLflow · Streamlit · FastAPI · Databricks

## Quickstart

```bash
pip install uv                 # if you don't have uv yet
uv sync                        # install dependencies
cp .env.example .env           # then add your GROQ_API_KEY
uv run pytest                  # run tests
uv run agentic-rag ingest      # download ~200 handbook pages, chunk, embed into Chroma
uv run agentic-rag search "What is the parental leave policy?"
uv run python scripts/sample_questions.py   # top-5 chunks for 10 sample questions
uv run agentic-rag ask "Can I take time off when my baby is born?"
uv run agentic-rag ask "Who manages the Security department?"
```

## Agent

```
START -> route --docs----> search_docs -> grade --enough--> answer_docs -> END
           |                    ^           |
           |                    +- rewrite -+  (not enough: one retry with a new query)
           +--sql-----> sql_query -> answer_sql -> END
           +--clarify-> ask_clarification -> END
```

- **route:** the LLM picks docs / SQL / clarify and writes 2-3 handbook-style rephrasings
  of the question ("baby is born" -> "parental leave policy")
- **search_docs:** hybrid search with every rephrasing, fused with RRF, then each chunk is
  reranked against every phrasing and keeps its best score (so rewrites aren't undone).
  The top 10 chunks each carry a short intro of their page ("page context"), so a chunk
  cut from the middle of a page still shows the page's main point
- **grade:** the LLM checks whether the excerpts answer the question; if not, it writes a
  new query and searches once more
- **sql_query:** LLM-written SQL over a fictional HR database (SQLite), validated as a
  single SELECT and run on a read-only connection
- **ask_clarification:** for vague questions, or "my" questions when the user is unknown
- **Citations:** answers cite numbered excerpts; only sources actually cited are returned
- **LLM:** Groq `qwen/qwen3.8-27b` behind an `LLM` interface (swappable for Databricks).
  Structured outputs fall back to JSON mode if a model's tool call fails.

**Model choice:** given identical excerpts for *"What are GitLab's company values?"*,
`gpt-oss-120b` (normal and high reasoning) answered with the retired CREDIT values, while
`qwen3.8-27b` correctly led with the current Operating Principles and explained the change.

## Retrieval pipeline

```
question ─┬─► BM25   (top 20) ──┐
          └─► vector (top 20) ──┴─► RRF fusion ─► cross-encoder reranker ─► top 5
```

- **BM25** catches exact terms (product names, acronyms); **vectors** catch paraphrases
- **RRF** merges the two lists by rank, so no score normalisation is needed
- **Reranker:** `ms-marco-MiniLM-L-6-v2` cross-encoder (ONNX via fastembed, CPU)

Early eyeball check on 10 sample questions (top-1 result is the right section):

| Setup | Correct top-1 |
|---|---|
| Vector only (Phase 2) | 5 / 10 |
| Hybrid + reranker | 7 / 10 |
| + must-include key pages (password guidelines, operating principles) | 8 / 10 |

Example: *"How do I report a security incident?"* went from *Anti-Harassment > Reporting a
Physical Threat* to *Security > Reporting an Incident*. Proper metrics come in Phase 5.

## Roadmap

- [x] Phase 1: Project scaffold
- [x] Phase 2: Ingestion pipeline (172 pages → 3,452 chunks, `agentic-rag ingest`)
- [x] Phase 3: Hybrid retrieval (vector + BM25, RRF) + cross-encoder reranking
- [x] Phase 4: LangGraph agent (routing, query rewriting, self-check retry, SQL, citations)
- [ ] Phase 5: Evaluation + Streamlit UI
- [ ] Phase 6: Databricks port

## Results

_Evaluation metrics will be reported here in Phase 5._

## License

Code: MIT. The GitLab handbook content is licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and is not stored in this repo.
