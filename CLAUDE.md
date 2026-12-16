# Agentic RAG — Enterprise Knowledge Assistant

## Goal
An agent that answers employee questions over a company knowledge base
(GitLab public handbook as the corpus). It decides whether to: search docs,
query structured data with SQL, or ask a clarifying question. Every answer cites sources.

## Stack
- Python 3.11, uv, LangGraph for the agent, Chroma (local) for vectors
- LLM: Groq (llama-3.3-70b-versatile); embeddings: local (Chroma ONNX MiniLM)
- Embeddings + LLM behind a provider interface (swap later to Databricks)
- MLflow for tracing + evaluation
- Streamlit UI, FastAPI backend
- Phase 6: port to Databricks (Vector Search, Mosaic AI Agent Framework, Model Serving)

## Structure
src/config/     settings loaded from .env
src/ingest/     load, clean, chunk, embed
src/retrieval/  hybrid search (vector + BM25), reranking
src/agent/      LangGraph graph, tools, prompts
src/eval/       golden Q&A set, MLflow evaluate
app/            Streamlit UI
tests/

## Commands
- Install: `python -m uv sync`
- Tests: `python -m uv run pytest`
- Lint: `python -m uv run ruff check .`

## Rules
- Keep retrieval and LLM providers behind interfaces (easy Databricks swap)
- Secrets only in .env (never commit). Provide .env.example
- Write a test for each module; run tests before saying a step is done
- Small commits after each working step
- Never commit downloaded data (data/) or the vector store (chroma/)

## Phases
1. Scaffold  2. Ingestion  3. Retrieval  4. Agent  5. Eval + UI  6. Databricks port
