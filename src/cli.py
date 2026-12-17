"""Command-line entry point. Commands are added phase by phase."""

import typer

app = typer.Typer(help="Agentic RAG enterprise knowledge assistant")


@app.command()
def info() -> None:
    """Show the current configuration (without secrets)."""
    from config import get_settings

    s = get_settings()
    typer.echo(f"LLM provider:       {s.llm_provider} ({s.llm_model})")
    typer.echo(f"Embedding provider: {s.embedding_provider}")
    typer.echo(f"API key set:        {'yes' if s.groq_api_key else 'no'}")
    typer.echo(f"Chroma dir:         {s.chroma_dir}")


@app.command()
def ingest(
    limit: int = typer.Option(None, help="Max pages to ingest (default: all, ~200)"),
    skip_download: bool = typer.Option(
        False, "--skip-download", help="Re-chunk and re-embed already-downloaded pages"
    ),
) -> None:
    """Download handbook pages, chunk them, embed them and store them in Chroma."""
    import logging
    import time

    from config import get_settings
    from ingest.embed import get_embedder
    from ingest.pipeline import make_store, run_ingest

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = get_settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    store = make_store(s.chroma_dir, get_embedder(s.embedding_provider))
    stats = run_ingest(s.data_dir, store, download=not skip_download, limit=limit)
    typer.echo(
        f"Ingested {stats.pages} pages -> {stats.chunks} chunks "
        f"({stats.stored} in Chroma) in {time.time() - start:.0f}s"
    )


@app.command()
def search(query: str, k: int = 5) -> None:
    """Quick vector-only search, to sanity-check ingestion."""
    from config import get_settings
    from ingest.embed import get_embedder
    from ingest.pipeline import make_store

    s = get_settings()
    store = make_store(s.chroma_dir, get_embedder(s.embedding_provider))
    for r in store.query(query, k=k):
        typer.echo(f"[{r['score']:.2f}] {r['metadata']['title']} > {r['metadata']['section']}")
        typer.echo(f"       {r['metadata']['url']}")


@app.command("seed-hr")
def seed_hr() -> None:
    """(Re)create the fictional HR SQLite database used by the sql_query tool."""
    from agent.hr_db import create_hr_db
    from config import get_settings

    path = create_hr_db(get_settings().sqlite_path)
    typer.echo(f"Created {path}")


@app.command()
def ask(question: str, trace: bool = typer.Option(True, help="show the agent's steps")) -> None:
    """Ask the agent a question."""
    import sys
    import warnings

    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    from agent.graph import ask as run
    from agent.graph import build_agent

    result = run(build_agent(), question)
    if trace:
        typer.echo("Steps:")
        for step in result.get("steps", []):
            typer.echo(f"  - {step}")
        typer.echo(f"Tools used: {', '.join(result.get('tools_used', [])) or 'none'}\n")
    typer.echo(result["answer"])
    if result.get("unsupported"):
        typer.echo(f"\n⚠ Not found in the sources, check before relying on it: "
                   f"{', '.join(result['unsupported'])}")
    if result.get("sources"):
        typer.echo("\nSources:")
        for src in result["sources"]:
            label = f"[{src['n']}] " if "n" in src else ""
            where = f"{src['title']} > {src['section']}" if src["section"] else src["title"]
            typer.echo(f"  {label}{where}  {src['url']}")


@app.command("eval")
def evaluate(
    model: str = typer.Option(None, help="agent LLM (default: LLM_MODEL from .env)"),
    judge: str = typer.Option(None, help="judge LLM (default: JUDGE_MODEL)"),
    retrieval_only: bool = typer.Option(False, "--retrieval-only",
                                        help="score search only: no LLM calls"),
    limit: int = typer.Option(None, help="only the first N questions"),
    pause: float = typer.Option(20.0, help="seconds between questions (Groq rate limits)"),
) -> None:
    """Evaluate on the golden set and log the run to MLflow. Resumes from cache."""
    import sys
    import warnings

    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    from agent.tools import TOP_K
    from config import get_settings
    from eval.run import load_golden, log_to_mlflow, run_eval
    from eval.run import retrieval_only as score_retrieval

    s = get_settings()
    items = load_golden()[:limit] if limit else load_golden()
    if retrieval_only:
        from retrieval.hybrid import build_retriever

        rows, summary = score_retrieval(build_retriever(), items, TOP_K)
        params = {"mode": "retrieval-only", "top_k": TOP_K, "n_questions": len(rows)}
        run_name, complete = "retrieval-only", True
    else:
        agent_model, judge_model = model or s.llm_model, judge or s.judge_model
        rows, summary, complete = run_eval(agent_model, judge_model, s.data_dir / "eval",
                                           items, pause_s=pause, log=typer.echo)
        params = {"mode": "agent", "agent_model": agent_model, "judge_model": judge_model,
                  "top_k": TOP_K, "n_questions": len(items), "complete": complete}
        run_name = agent_model + ("" if complete else " (incomplete)")
    run_id = log_to_mlflow(rows, summary, params, s.mlflow_tracking_uri, run_name)
    typer.echo(f"\n{'Complete' if complete else 'INCOMPLETE'}: {len(rows)} questions scored")
    for k, v in summary.items():
        typer.echo(f"  {k:36} {v}")
    typer.echo(f"MLflow run {run_id}. View with: mlflow ui --backend-store-uri "
               f"{s.mlflow_tracking_uri}")


if __name__ == "__main__":
    app()
