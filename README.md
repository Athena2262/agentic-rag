# Agentic RAG — Enterprise Knowledge Assistant

An AI agent that answers employee questions over a company knowledge base, using the
[GitLab public handbook](https://handbook.gitlab.com/) as the corpus. The agent decides
whether to **search documents**, **query structured HR data with SQL**, or **ask a clarifying
question**, and every answer cites its sources.

> Status: 🚧 in progress (Phase 2 of 6 done: ingestion)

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

Python 3.11 · uv · LangGraph · Groq (Llama 3.3) · Chroma · BM25 · MLflow · Streamlit · FastAPI · Databricks

## Quickstart

```bash
pip install uv                 # if you don't have uv yet
uv sync                        # install dependencies
cp .env.example .env           # then add your GROQ_API_KEY
uv run pytest                  # run tests
uv run agentic-rag ingest      # download ~200 handbook pages, chunk, embed into Chroma
uv run agentic-rag search "What is the parental leave policy?"
```

## Roadmap

- [x] Phase 1: Project scaffold
- [x] Phase 2: Ingestion pipeline (172 pages → 3,452 chunks, `agentic-rag ingest`)
- [ ] Phase 3: Hybrid retrieval + reranking
- [ ] Phase 4: LangGraph agent
- [ ] Phase 5: Evaluation + Streamlit UI
- [ ] Phase 6: Databricks port

## Results

_Evaluation metrics will be reported here in Phase 5._

## License

Code: MIT. The GitLab handbook content is licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and is not stored in this repo.
