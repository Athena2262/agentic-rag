"""Run the golden set through the agent, score it, and log the run to MLflow.

Groq's free tier allows ~100 requests/day per model, and a full run needs more than that.
So every agent answer and judge verdict is cached on disk (data/eval/...). If the daily limit
is hit, the run stops cleanly, logs what it has as "incomplete", and the next run resumes
from the cache without repeating any LLM calls.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from statistics import mean

from eval.judge import SCORE, judge_answer
from eval.metrics import keyword_hit, retrieval_scores, route_correct

GOLDEN_PATH = Path(__file__).with_name("golden_set.jsonl")


class QuotaExhausted(RuntimeError):
    """Groq refused because a daily limit was reached; resume tomorrow."""


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _safe(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", name)


def _is_rate_limit(e: Exception) -> bool:
    text = f"{type(e).__name__} {e}".lower()
    return "ratelimit" in text or "rate_limit" in text or "429" in text


def _cached(path: Path, compute: Callable[[], dict]) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        value = compute()
    except Exception as e:
        if _is_rate_limit(e):
            raise QuotaExhausted(str(e)[:300]) from e
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return value


def run_agent_on(agent, question: str) -> dict:
    from agent.graph import _format_excerpts

    start = time.time()
    out = agent.invoke({"question": question})
    chunks = out.get("chunks", [])
    return {
        "route": out.get("route", ""),
        "answer": out.get("answer", ""),
        "tools_used": out.get("tools_used", []),
        "steps": out.get("steps", []),
        "unsupported": out.get("unsupported", []),
        "retrieved_doc_ids": [c["metadata"]["doc_id"] for c in chunks],
        "excerpts": _format_excerpts(chunks) if chunks else "",
        "latency_s": round(time.time() - start, 1),
    }


def score_item(item: dict, result: dict, verdict: dict | None) -> dict:
    cat = item["category"]
    row = {
        "id": item["id"], "category": cat, "question": item["question"],
        "route": result["route"], "route_ok": route_correct(cat, result["route"]),
        "keyword_hit": keyword_hit(result["answer"], item["must_include"]),
        "answer": result["answer"], "latency_s": result["latency_s"],
        "unsupported_after_verify": len(result["unsupported"]),
    }
    r = retrieval_scores(result["retrieved_doc_ids"], item["expected_docs"])
    row.update({f"retrieval_{k}": v for k, v in (r or {}).items()})
    if cat in ("docs", "unanswerable") and verdict:
        row["correctness"] = SCORE[verdict["correctness"]]
        row["grounded"] = float(verdict["grounded"])
        row["judge_notes"] = verdict["reasoning"]
        row["judge_unsupported"] = "; ".join(verdict["unsupported_claims"])
    elif cat == "sql":
        row["correctness"] = row["keyword_hit"] if row["route_ok"] else 0.0
    elif cat == "clarify":
        row["correctness"] = float(row["route_ok"])
    return row


def summarize(rows: list[dict]) -> dict:
    def avg(key, cats=None):
        vals = [r[key] for r in rows
                if r.get(key) is not None and (cats is None or r["category"] in cats)]
        return round(mean(vals), 3) if vals else None

    summary = {
        "correctness": avg("correctness"),
        "correctness_docs": avg("correctness", {"docs"}),
        "groundedness": avg("grounded"),
        "route_accuracy": avg("route_ok"),
        "keyword_hit": avg("keyword_hit"),
        "retrieval_hit": avg("retrieval_hit"),
        "retrieval_recall": avg("retrieval_recall"),
        "retrieval_mrr": avg("retrieval_mrr"),
        "latency_s": avg("latency_s"),
        "answers_with_unsupported_details": sum(r["unsupported_after_verify"] > 0 for r in rows),
        "n_scored": len(rows),
    }
    return {k: v for k, v in summary.items() if v is not None}


def run_eval(
    agent_model: str,
    judge_model: str,
    cache_dir: Path,
    items: list[dict] | None = None,
    agent=None,
    judge_llm=None,
    pause_s: float = 0.0,
    log: Callable[[str], None] = print,
) -> tuple[list[dict], dict, bool]:
    """Returns (rows, summary, complete). Builds the agent/judge lazily so a fully cached
    run makes no LLM calls at all."""
    items = items if items is not None else load_golden()
    run_dir = cache_dir / _safe(agent_model)
    rows: list[dict] = []
    complete = True
    for item in items:
        agent_path = run_dir / f"{item['id']}.json"
        judge_path = run_dir / f"{item['id']}.judge-{_safe(judge_model)}.json"
        needs_llm = not agent_path.exists() or (
            item["category"] in ("docs", "unanswerable") and not judge_path.exists())
        try:
            if agent is None and not agent_path.exists():
                from agent.graph import build_agent
                agent = build_agent(agent_model)
            result = _cached(agent_path, lambda a=agent, q=item["question"]: run_agent_on(a, q))
            verdict = None
            if item["category"] in ("docs", "unanswerable"):
                if judge_llm is None and not judge_path.exists():
                    from agent.llm import get_llm
                    judge_llm = get_llm(judge_model)
                def judge_it(j=judge_llm, it=item, res=result) -> dict:
                    return judge_answer(j, it["question"], it["reference"], res["excerpts"],
                                        res["answer"]).model_dump()

                verdict = _cached(judge_path, judge_it)
        except QuotaExhausted as e:
            log(f"Rate limit reached at {item['id']}: stopping. Re-run later to resume.\n  {e}")
            complete = False
            break
        rows.append(score_item(item, result, verdict))
        log(f"{item['id']}: route={result['route']:<7} correctness="
            f"{rows[-1].get('correctness', '-')}")
        if needs_llm and pause_s:
            time.sleep(pause_s)  # spread token use under Groq's per-minute limit
    return rows, summarize(rows), complete


def log_to_mlflow(rows, summary, params: dict, settings, run_name: str,
                  tags: dict | None = None) -> str:
    """Log one eval run (params, metrics, per-question table) to the configured MLflow store:
    the local mlflow.db or the Databricks workspace."""
    import mlflow

    from tracking import use_tracking

    use_tracking(settings)
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in summary.items()})
        if rows:
            columns = list(dict.fromkeys(k for r in rows for k in r))  # first-seen order
            mlflow.log_table({c: [r.get(c) for r in rows] for c in columns}, "results.json")
        return run.info.run_id


def retrieval_only(retriever, items: list[dict], k: int) -> tuple[list[dict], dict]:
    """Score search alone with the raw question (no LLM rewrites): free and deterministic."""
    rows = []
    for item in items:
        if not item["expected_docs"]:
            continue
        found = retriever.retrieve_multi([item["question"]], k=k)
        scores = retrieval_scores([c["metadata"]["doc_id"] for c in found], item["expected_docs"])
        rows.append({"id": item["id"], "category": item["category"],
                     **{f"retrieval_{key}": v for key, v in scores.items()}})
    summary = {key: round(mean(r[f"retrieval_{key}"] for r in rows), 3)
               for key in ("hit", "recall", "mrr")}
    return rows, {f"retrieval_{k}": v for k, v in summary.items()} | {"n_scored": len(rows)}
