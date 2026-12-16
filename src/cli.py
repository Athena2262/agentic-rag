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


if __name__ == "__main__":
    app()
