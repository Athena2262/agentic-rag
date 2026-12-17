"""Evaluation tests: metrics, scoring, caching/resume and quota handling. No real LLM calls."""

import json

from eval.judge import Verdict
from eval.metrics import keyword_hit, retrieval_scores, route_correct
from eval.run import GOLDEN_PATH, load_golden, run_eval, score_item, summarize

# --- golden set ---------------------------------------------------------------------------

def test_golden_set_is_well_formed():
    items = load_golden()
    assert len(items) == 30
    assert len({i["id"] for i in items}) == 30
    for i in items:
        assert i["category"] in {"docs", "unanswerable", "sql", "clarify"}
        assert i["question"] and i["reference"]
        if i["category"] == "docs":
            assert i["expected_docs"], i["id"]
    assert GOLDEN_PATH.exists()


# --- metrics ------------------------------------------------------------------------------

def test_keyword_hit_ignores_case_and_markdown():
    assert keyword_hit("You get **16 Weeks** of leave", ["16 weeks"]) == 1.0
    keys = ["Speed with Quality", "Customer Outcomes"]
    assert keyword_hit("Speed with Quality only", keys) == 0.5
    assert keyword_hit("anything", []) is None


def test_route_correct_maps_unanswerable_to_docs():
    assert route_correct("unanswerable", "docs")
    assert not route_correct("clarify", "sql")


def test_retrieval_scores():
    s = retrieval_scores(["x", "a", "y", "b"], ["a", "b", "c"])
    assert s == {"hit": 1.0, "recall": 2 / 3, "mrr": 0.5}
    assert retrieval_scores(["x"], ["a"]) == {"hit": 0.0, "recall": 0.0, "mrr": 0.0}
    assert retrieval_scores(["x"], []) is None


# --- scoring --------------------------------------------------------------------------------

RESULT = {"route": "docs", "answer": "16 weeks [1]", "unsupported": [], "latency_s": 1.0,
          "retrieved_doc_ids": ["a"], "excerpts": "", "tools_used": [], "steps": []}


def test_score_docs_uses_judge():
    item = {"id": "d", "category": "docs", "question": "q", "must_include": ["16 weeks"],
            "expected_docs": ["a"]}
    verdict = Verdict(correctness="partial", grounded=False, unsupported_claims=["x"],
                      reasoning="r").model_dump()
    row = score_item(item, RESULT, verdict)
    assert row["correctness"] == 0.5 and row["grounded"] == 0.0
    assert row["retrieval_hit"] == 1.0 and row["keyword_hit"] == 1.0


def test_score_sql_and_clarify_are_deterministic():
    sql = {"id": "s", "category": "sql", "question": "q", "must_include": ["Hiro Novak"],
           "expected_docs": []}
    row = score_item(sql, {**RESULT, "route": "sql", "answer": "Hiro Novak."}, None)
    assert row["correctness"] == 1.0 and "retrieval_hit" not in row
    clar = {"id": "c", "category": "clarify", "question": "q", "must_include": [],
            "expected_docs": []}
    assert score_item(clar, {**RESULT, "route": "docs"}, None)["correctness"] == 0.0


def test_summarize_averages_only_available_values():
    rows = [{"category": "docs", "correctness": 1.0, "grounded": 1.0, "route_ok": True,
             "keyword_hit": None, "latency_s": 2, "unsupported_after_verify": 0},
            {"category": "sql", "correctness": 0.0, "route_ok": True, "keyword_hit": 0.0,
             "latency_s": 4, "unsupported_after_verify": 1}]
    s = summarize(rows)
    assert s["correctness"] == 0.5 and s["groundedness"] == 1.0
    assert s["correctness_docs"] == 1.0 and s["answers_with_unsupported_details"] == 1


# --- runner: caching, resume, quota ---------------------------------------------------------

class FakeAgent:
    def __init__(self, fail_on=None):
        self.calls = 0
        self.fail_on = fail_on

    def invoke(self, state):
        self.calls += 1
        if state["question"] == self.fail_on:
            raise RuntimeError("Error code: 429 rate_limit_exceeded: requests per day")
        return {"route": "docs", "answer": "16 weeks [1]", "chunks": [], "steps": [],
                "tools_used": [], "unsupported": []}


class FakeJudge:
    def __init__(self):
        self.calls = 0

    def structured(self, system, user, schema):
        self.calls += 1
        return Verdict(correctness="correct", grounded=True, reasoning="ok")


ITEMS = [{"id": f"d{i}", "category": "docs", "question": f"q{i}", "reference": "r",
          "must_include": [], "expected_docs": ["a"]} for i in range(3)]


def test_run_eval_caches_and_resumes_without_new_calls(tmp_path):
    agent, judge = FakeAgent(), FakeJudge()
    rows, summary, complete = run_eval("m", "j", tmp_path, ITEMS, agent, judge, log=lambda s: 0)
    assert complete and len(rows) == 3 and agent.calls == 3 and judge.calls == 3
    assert summary["correctness"] == 1.0

    agent2, judge2 = FakeAgent(), FakeJudge()
    rows2, _, _ = run_eval("m", "j", tmp_path, ITEMS, agent2, judge2, log=lambda s: 0)
    assert agent2.calls == 0 and judge2.calls == 0  # everything from cache
    assert rows2 == rows


def test_daily_quota_stops_cleanly_and_keeps_progress(tmp_path):
    rows, _, complete = run_eval("m", "j", tmp_path, ITEMS, FakeAgent(fail_on="q1"),
                                 FakeJudge(), log=lambda s: 0)
    assert not complete and [r["id"] for r in rows] == ["d0"]
    cached = json.loads((tmp_path / "m" / "d0.json").read_text(encoding="utf-8"))
    assert cached["answer"] == "16 weeks [1]"
    # next day: resumes, re-running only the missing questions
    agent = FakeAgent()
    rows, _, complete = run_eval("m", "j", tmp_path, ITEMS, agent, FakeJudge(), log=lambda s: 0)
    assert complete and len(rows) == 3 and agent.calls == 2
