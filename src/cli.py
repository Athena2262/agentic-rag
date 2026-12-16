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


if __name__ == "__main__":
    app()
