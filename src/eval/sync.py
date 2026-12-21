"""Copy eval runs from the local MLflow store (mlflow.db) to Databricks MLflow.

Each run keeps its name, params, metrics and per-question results table. The copy is tagged
with the local run id, so syncing again only copies runs that aren't there yet.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime

from eval.run import log_to_mlflow
from tracking import EXPERIMENT, with_store

SYNC_TAG = "synced_from_run_id"


def table_rows(table: dict | list) -> list[dict]:
    """Rows from an MLflow table artifact ({"columns": [...], "data": [[...]]})."""
    if isinstance(table, dict) and "columns" in table:
        return [dict(zip(table["columns"], row, strict=True)) for row in table["data"]]
    return list(table)


def local_runs(source_uri: str, experiment: str = EXPERIMENT) -> list[dict]:
    """Finished runs in the local store, oldest first, with their results table."""
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=source_uri)
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        return []
    runs = client.search_runs([exp.experiment_id], "attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time ASC"], max_results=1000)
    out = []
    for run in runs:
        rows = []
        if any(a.path == "results.json" for a in client.list_artifacts(run.info.run_id)):
            with tempfile.TemporaryDirectory() as tmp:
                path = client.download_artifacts(run.info.run_id, "results.json", tmp)
                with open(path, encoding="utf-8") as f:
                    rows = table_rows(json.load(f))
        out.append({"run_id": run.info.run_id, "name": run.info.run_name,
                    "start_time": run.info.start_time, "params": dict(run.data.params),
                    "metrics": dict(run.data.metrics), "rows": rows})
    return out


def already_synced(settings) -> set[str]:
    """Local run ids that already have a copy in the target experiment."""
    import mlflow

    from tracking import use_tracking

    use_tracking(settings)
    found = mlflow.search_runs(output_format="list", max_results=1000)
    return {r.data.tags[SYNC_TAG] for r in found if SYNC_TAG in r.data.tags}


def sync_runs(s, source_uri: str = "sqlite:///mlflow.db", target_uri: str = "databricks",
              log: Callable[[str], None] = print) -> tuple[int, int]:
    """Copy local runs to the target store. Returns (copied, skipped)."""
    target = with_store(s, target_uri)
    runs = local_runs(source_uri)
    done = already_synced(target)
    copied = skipped = 0
    for run in runs:
        if run["run_id"] in done:
            skipped += 1
            continue
        started = datetime.fromtimestamp(run["start_time"] / 1000, UTC).isoformat()
        log_to_mlflow(run["rows"], run["metrics"], run["params"], target, run["name"],
                      tags={SYNC_TAG: run["run_id"], "original_start_time": started,
                            "source": "local mlflow.db"})
        copied += 1
        log(f"  copied  {run['name']}")
    return copied, skipped
