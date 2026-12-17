# Agentic RAG — Enterprise Knowledge Assistant

An AI agent that answers employee questions over a company knowledge base, using the
[GitLab public handbook](https://handbook.gitlab.com/) as the corpus. The agent decides
whether to **search documents**, **query structured HR data with SQL**, or **ask a clarifying
question**, and every answer cites its sources.

> Status: 🚧 in progress (Phase 5 of 6 done: evaluation + UI)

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

Python 3.11 · uv · LangGraph · Qwen3.8 27B (DeepInfra or Groq) · Chroma · BM25 · MLflow · Streamlit · FastAPI · Databricks

## Quickstart

```bash
pip install uv                 # if you don't have uv yet
uv sync                        # install dependencies
cp .env.example .env           # then add DEEPINFRA_API_KEY (or set LLM_PROVIDER=groq + GROQ_API_KEY)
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
- **verify:** a deterministic grounding check (no LLM) looks for acronyms, quoted names,
  numbers, emails and links in the answer that don't appear in the excerpts. If any are
  found, the LLM revises the answer once; anything still unsupported is shown as a warning.
  Example: an answer invented *"Safety Incident On-Calling (SEON)"*; the check flagged
  `SEON` and the misquoted name, and the revision corrected it to the handbook's
  *"Engaging the Security Engineer On-Call"*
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
Physical Threat* to *Security > Reporting an Incident*. Measured metrics are under [Results](#results).

## Roadmap

- [x] Phase 1: Project scaffold
- [x] Phase 2: Ingestion pipeline (172 pages → 3,452 chunks, `agentic-rag ingest`)
- [x] Phase 3: Hybrid retrieval (vector + BM25, RRF) + cross-encoder reranking
- [x] Phase 4: LangGraph agent (routing, query rewriting, self-check retry, SQL, citations)
- [x] Phase 5: Evaluation (golden set, LLM judge, MLflow) + Streamlit UI
- [ ] Phase 6: Databricks port

## Results

Evaluated on a 30-question golden set ([src/eval/golden_set.jsonl](src/eval/golden_set.jsonl)):
21 handbook questions, 1 unanswerable, 5 SQL and 3 that need a clarifying question.
Every run is logged to MLflow (experiment `agentic-rag-eval`).

**Retrieval** (21 docs questions, does the right handbook page reach the top 10?):

| Hit rate | Recall | MRR |
|---|---|---|
| 0.952 | 0.913 | 0.845 |

Known miss: *"What benefits does GitLab offer?"* gets country-specific benefit pages
instead of the company-wide one.

**Agent** (all 30 questions, answers judged by `openai/gpt-oss-120b`):

| Correctness | Groundedness | Route accuracy | Keyword hit | Retrieval hit / recall / MRR | Avg latency |
|---|---|---|---|---|---|
| 0.967 | 0.955 | 1.00 | 0.962 | 1.00 / 0.96 / 0.897 | 45 s |

- 28 of 30 answers judged fully correct; 2 *partial* (d08, d16). All 5 SQL questions, all 3
  clarifying questions and the unanswerable one were handled correctly.
- Retrieval inside the agent beats retrieval alone (hit 1.00 vs 0.952): query rewriting and the
  grade → search-again loop recover the page that plain search misses.
- The self-check flagged no answers with unsupported details.

_Run notes: Qwen3.8 27B for every question. d01–d16 ran on Groq (stopped at the free tier's daily
token cap); the rest on DeepInfra with `reasoning_effort=low`, because unlimited reasoning made
one answer think for minutes without replying. Answers are cached, so the eval resumes where it
stopped._

| Metric | What it checks |
|---|---|
| Route accuracy | Did the agent pick docs / SQL / clarify correctly? |
| Keyword hit | Does the answer contain the facts it must include? |
| Correctness | LLM judge: correct = 1, partial = 0.5, incorrect = 0 |
| Groundedness | LLM judge: is every claim backed by the cited excerpts? |

```bash
uv run agentic-rag eval --retrieval-only        # no LLM calls, about a minute
uv run agentic-rag eval                         # full agent + judge (resumable)
uv run agentic-rag eval --model openai/gpt-oss-120b   # compare another model
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## UI

```bash
uv run streamlit run app/streamlit_app.py
```

A chat UI with example questions in the sidebar. Each answer shows its numbered sources,
a warning when the self-check finds unsupported details, and a "How I answered" panel
with the agent's steps (route, searches, grading, SQL).

## License

Code: MIT. The GitLab handbook content is licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and is not stored in this repo.
