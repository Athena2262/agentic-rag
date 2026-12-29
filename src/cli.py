"""Command-line entry point. Commands are added phase by phase."""

from typing import Annotated

import typer

app = typer.Typer(help="Agentic RAG enterprise knowledge assistant")


@app.command()
def info() -> None:
    """Show the current configuration (without secrets)."""
    from config import get_settings

    s = get_settings()
    keys = {"groq": s.groq_api_key, "deepinfra": s.deepinfra_api_key,
            "databricks": s.databricks_token}
    typer.echo(f"LLM provider:       {s.llm_provider} ({s.llm_model})")
    typer.echo(f"Retrieval:          {s.retrieval_provider}")
    typer.echo(f"HR SQL:             {s.sql_provider}")
    typer.echo(f"Embedding provider: {s.embedding_provider}")
    typer.echo(f"API key set:        {'yes' if keys.get(s.llm_provider) else 'no'}")
    typer.echo(f"Chroma dir:         {s.chroma_dir}")
    if "databricks" in (s.llm_provider, s.retrieval_provider, s.sql_provider):
        typer.echo(f"Databricks:         {s.databricks_host or '(DATABRICKS_HOST not set)'} "
                   f"-> {s.databricks_prefix}")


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
    _print_trace_link()


def _print_trace_link() -> None:
    """When MLFLOW_TRACING=true, say where the trace of this run went."""
    from config import get_settings

    s = get_settings()
    if not s.mlflow_tracing:
        return
    import mlflow

    from tracking import experiment_name, is_databricks

    mlflow.flush_trace_async_logging()
    trace_id = mlflow.get_last_active_trace_id()
    if not trace_id:
        typer.echo("\n(No MLflow trace was recorded.)")
        return
    if is_databricks(s.mlflow_tracking_uri):
        exp = mlflow.get_experiment_by_name(experiment_name(s))
        typer.echo(f"\nTrace: {s.databricks_host.rstrip('/')}/ml/experiments/"
                   f"{exp.experiment_id}/traces/{trace_id.split('/')[-1]}")
    else:
        typer.echo(f"\nTrace {trace_id} saved to {s.mlflow_tracking_uri}. "
                   f"View with: mlflow ui --backend-store-uri {s.mlflow_tracking_uri} (Traces tab)")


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
    backend = _backend_label(s)
    providers = {"llm_provider": s.llm_provider, "retrieval_provider": s.retrieval_provider,
                 "sql_provider": s.sql_provider}
    suffix = "" if backend == "local" else f" [{backend}]"
    if retrieval_only:
        from retrieval.hybrid import build_retriever

        rows, summary = score_retrieval(build_retriever(), items, TOP_K)
        params = {"mode": "retrieval-only", "top_k": TOP_K, "n_questions": len(rows),
                  **providers}
        run_name, complete = "retrieval-only" + suffix, True
    else:
        agent_model, judge_model = model or s.llm_model, judge or s.judge_model
        # Answers are cached per model; a different backend must not reuse local answers.
        cache = s.data_dir / "eval" if backend == "local" else s.data_dir / "eval" / backend
        rows, summary, complete = run_eval(agent_model, judge_model, cache,
                                           items, pause_s=pause, log=typer.echo)
        params = {"mode": "agent", "agent_model": agent_model, "judge_model": judge_model,
                  "top_k": TOP_K, "n_questions": len(items), "complete": complete,
                  **providers}
        run_name = agent_model + suffix + ("" if complete else " (incomplete)")
    run_id = log_to_mlflow(rows, summary, params, s, run_name)
    typer.echo(f"\n{'Complete' if complete else 'INCOMPLETE'}: {len(rows)} questions scored")
    for k, v in summary.items():
        typer.echo(f"  {k:36} {v}")
    typer.echo(f"MLflow run {run_id}. {_where_runs_are(s)}")


def _where_runs_are(s) -> str:
    from tracking import is_databricks

    if is_databricks(s.mlflow_tracking_uri):
        return "View it in Databricks: Experiments (left sidebar) > agentic-rag-eval."
    return f"View with: mlflow ui --backend-store-uri {s.mlflow_tracking_uri}"


@app.command()
def ablation(
    group: Annotated[list[str] | None, typer.Option(
        "--group", help="only these groups: components, rrf_k, chunk size, embedder "
                        "(baseline always runs)")] = None,
    log_runs: bool = typer.Option(True, "--mlflow/--no-mlflow", help="log each run to MLflow"),
) -> None:
    """Change one retrieval setting at a time and compare search scores. No LLM calls."""
    import sys
    import warnings

    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    from dataclasses import asdict

    from agent.tools import TOP_K
    from config import get_settings
    from eval.ablation import EXPERIMENTS, AblationRunner, format_table
    from eval.run import load_golden, log_to_mlflow

    s = get_settings()
    chosen = [e for e in EXPERIMENTS if e.group == "baseline" or not group or e.group in group]
    runner = AblationRunner(s.data_dir / "raw", s.data_dir / "ablation",
                            str(s.reranker_cache_dir), log=typer.echo)
    items, results = load_golden(), []
    for i, exp in enumerate(chosen, 1):
        typer.echo(f"[{i}/{len(chosen)}] {exp.group}: {exp.name}")
        r = runner.run(exp, items, TOP_K)
        results.append(r)
        typer.echo(f"  hit {r['retrieval_hit']}  recall {r['retrieval_recall']}  "
                   f"mrr {r['retrieval_mrr']}")
        if log_runs:
            params = {"mode": "ablation", "top_k": TOP_K, "n_chunks": r["n_chunks"],
                      **{k: v for k, v in asdict(exp).items() if k != "name"}}
            metrics = {k: v for k, v in r.items() if k.startswith("retrieval_")}
            log_to_mlflow([], metrics, params, s, f"ablation: {exp.name}",
                          tags={"ablation_group": exp.group})
    typer.echo("\n" + format_table(results))
    typer.echo(f"\n{len(items)} golden questions; {results[0]['n_scored']} have an expected page "
               "(one question = about 0.048 of hit rate).")


@app.command("mlflow-sync")
def mlflow_sync(
    source: str = typer.Option("sqlite:///mlflow.db", help="local MLflow store to copy from"),
) -> None:
    """Copy local eval runs (scores + per-question tables) to Databricks MLflow."""
    import sys
    import warnings

    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    from config import get_settings
    from eval.sync import sync_runs
    from tracking import experiment_name, with_store

    s = get_settings()
    target = experiment_name(with_store(s, "databricks"))
    typer.echo(f"Copying runs from {source} to Databricks experiment {target}:")
    copied, skipped = sync_runs(s, source, log=typer.echo)
    typer.echo(f"Done: {copied} copied, {skipped} already there. "
               "Open Databricks > Experiments > agentic-rag-eval to see them.")


def _backend_label(s) -> str:
    """'local' when search and SQL run locally, else e.g. 'retrieval-databricks_sql-local'."""
    if s.retrieval_provider == "local" and s.sql_provider == "local":
        return "local"
    return f"retrieval-{s.retrieval_provider}_sql-{s.sql_provider}"


# --- Databricks (Phase 6) -------------------------------------------------------------------


@app.command("dbx-setup")
def dbx_setup(
    skip_index: bool = typer.Option(False, "--skip-index", help="load the tables only"),
) -> None:
    """Load chunks + HR tables into Delta, then create the Vector Search endpoint and index."""
    from config import get_settings
    from dbx.client import workspace_client
    from dbx.load import load_all
    from dbx.sql import DatabricksSQL
    from dbx.vector_index import ensure_endpoint, ensure_index

    s = get_settings()
    _require_local_data(s)
    w = workspace_client(s)
    sql = DatabricksSQL.from_settings(s)
    typer.echo(f"Loading tables into {s.databricks_prefix} (warehouse {sql.warehouse_id}):")
    load_all(w, sql, s.databricks_catalog, s.databricks_schema, s.data_dir / "chunks.jsonl",
             s.sqlite_path, log=typer.echo)
    if skip_index:
        return
    typer.echo("Vector Search:")
    ensure_endpoint(w, s.databricks_vs_endpoint, log=typer.echo)
    ensure_index(w, s, log=typer.echo)
    typer.echo("Done. The index embeds in the background: run `agentic-rag dbx-check` until "
               "it reports ready.")


@app.command("dbx-check")
def dbx_check(
    query: str = typer.Option("What should I do if I lose my laptop?",
                              help="sample search to run against the index"),
) -> None:
    """Validation level 1: Delta row counts match local data and the index is ready."""
    import sys

    from config import get_settings
    from dbx.client import workspace_client
    from dbx.load import CHUNKS_TABLE, expected_counts
    from dbx.sql import DatabricksSQL
    from dbx.vector_index import DatabricksVectorIndex, index_name, index_status

    sys.stdout.reconfigure(encoding="utf-8")
    s = get_settings()
    _require_local_data(s)
    w = workspace_client(s)
    sql = DatabricksSQL.from_settings(s)
    ok = True
    expected = expected_counts(s.data_dir / "chunks.jsonl", s.sqlite_path)
    for table, want in expected.items():
        got = sql.query(f"SELECT COUNT(*) FROM {table}")["rows"][0][0]
        ok &= got == want
        typer.echo(f"  {'OK  ' if got == want else 'FAIL'} {table}: {got} rows (local {want})")
    pages = sql.query(f"SELECT COUNT(DISTINCT doc_id) FROM {CHUNKS_TABLE}")["rows"][0][0]
    typer.echo(f"       {pages} distinct pages")

    st = index_status(w, s)
    ready = st["ready"] and st["indexed_rows"] == expected[CHUNKS_TABLE]
    ok &= ready
    typer.echo(f"  {'OK  ' if ready else 'WAIT'} index: ready={st['ready']}, "
               f"{st['indexed_rows']} rows indexed {st['message']}".rstrip())
    if st["ready"]:
        hits = DatabricksVectorIndex(w, index_name(s)).query(query, k=3)
        typer.echo(f"\nSample hybrid search: {query!r}")
        for h in hits:
            m = h["metadata"]
            typer.echo(f"  [{h['score']:.3f}] {m['title']} > {m['section']}")
    typer.echo("\nAll checks passed." if ok else "\nNot ready yet (see above).")
    raise typer.Exit(0 if ok else 1)


@app.command("dbx-deploy")
def dbx_deploy(
    register_only: bool = typer.Option(
        False, "--register-only", help="log and register the model, but don't deploy it"),
) -> None:
    """Register the agent in Unity Catalog and deploy it to a serving endpoint + Review App."""
    import sys

    from config import get_settings
    from dbx.client import pick_warehouse_id, workspace_client
    from dbx.deploy import (
        deploy_endpoint,
        llm_key,
        log_and_register,
        registered_name,
        store_secret,
    )

    sys.stdout.reconfigure(encoding="utf-8")
    s = get_settings()
    llm_key(s)  # fail early if the LLM provider can't be deployed
    w = workspace_client(s)
    warehouse_id = pick_warehouse_id(w, s.databricks_warehouse_id)
    typer.echo(f"Agent LLM: {s.llm_provider} ({s.llm_model})")
    typer.echo("1/3 Secret")
    store_secret(w, s, log=typer.echo)
    typer.echo(f"2/3 Logging and registering {registered_name(s)}...")
    uri, model_version = log_and_register(s, warehouse_id)
    typer.echo(f"  registered version {model_version} ({uri})")
    if register_only:
        return
    typer.echo("3/3 Deploying (the endpoint takes ~15 minutes to become ready)...")
    d = deploy_endpoint(s, model_version, warehouse_id)
    typer.echo(f"  endpoint:   {d.endpoint_name}")
    typer.echo(f"  review app: {d.review_app_url}")
    typer.echo("Check progress with `agentic-rag dbx-endpoint`.")


@app.command("dbx-endpoint")
def dbx_endpoint(
    question: str = typer.Argument(None, help="a question to send once the endpoint is ready"),
) -> None:
    """Show the serving endpoint's state, and optionally ask it a question."""
    import sys

    from config import get_settings
    from dbx.client import workspace_client
    from dbx.deploy import ENDPOINT_NAME

    sys.stdout.reconfigure(encoding="utf-8")
    # an answer can take minutes when the endpoint is waking up from zero
    w = workspace_client(get_settings(), timeout_seconds=300)
    ep = w.serving_endpoints.get(ENDPOINT_NAME)
    state = ep.state
    ready = getattr(state.ready, "value", state.ready)
    update = getattr(state.config_update, "value", state.config_update)
    typer.echo(f"{ENDPOINT_NAME}: ready={ready}, config update={update}")
    if not question:
        return
    if ready != "READY":
        raise typer.BadParameter("The endpoint isn't ready yet")
    resp = w.api_client.do(
        "POST", f"/serving-endpoints/{ENDPOINT_NAME}/invocations",
        body={"input": [{"role": "user", "content": question}]},
    )
    for item in resp.get("output", []):
        for part in item.get("content", []):
            typer.echo(part.get("text", ""))


def _require_local_data(s) -> None:
    missing = [p for p in (s.data_dir / "chunks.jsonl", s.sqlite_path) if not p.exists()]
    if missing:
        raise typer.BadParameter(
            f"Missing {', '.join(map(str, missing))}: run `agentic-rag ingest --skip-download` "
            "and `agentic-rag seed-hr` first."
        )


if __name__ == "__main__":
    app()
