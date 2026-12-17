"""Streamlit chat UI for the GitLab handbook assistant.

Run:  uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import warnings

import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="GitLab Handbook Assistant", page_icon="💬", layout="centered")

EXAMPLES = [
    "Can I take time off when my baby is born?",
    "What are GitLab's company values?",
    "How do I report an urgent security incident?",
    "Who manages the Security department?",
    "How many PTO days do I have left?",
]
TOOL_LABELS = {"search_docs": "📄 Handbook search", "sql_query": "🗄️ HR database (SQL)",
               "ask_clarification": "❓ Clarifying question"}


@st.cache_resource(show_spinner="Loading search index and models…")
def get_agent():
    from agent.graph import build_agent

    return build_agent()


def render_result(result: dict) -> None:
    """Answer details below the text: warnings, sources, and how the agent got there."""
    if result.get("unsupported"):
        st.warning("Not found in the sources, check before relying on it: "
                   + ", ".join(result["unsupported"]))

    sources = result.get("sources") or []
    doc_sources = [s for s in sources if s.get("url")]
    if doc_sources:
        st.markdown("**Sources**")
        for s in doc_sources:
            where = f"{s['title']} › {s['section']}" if s["section"] else s["title"]
            st.markdown(f"- [{s['n']}] [{where}]({s['url']})")
    elif sources:  # SQL answers cite the HR database
        st.caption("Source: HR database (fictional data)")

    tools = result.get("tools_used") or []
    with st.expander("How I answered: " + (" → ".join(TOOL_LABELS.get(t, t) for t in tools)
                                            or "no tools")):
        for step in result.get("steps", []):
            st.markdown(f"- `{step}`")
        if result.get("sql"):
            st.code(result["sql"], language="sql")


def run_agent(question: str) -> dict:
    try:
        return get_agent().invoke({"question": question})
    except Exception as e:  # show a friendly message instead of a stack trace
        text = str(e).lower()
        if "rate_limit" in text or "429" in text:
            msg = ("The language model's rate limit was reached (Groq free tier). "
                   "Please wait a minute and try again.")
        else:
            msg = f"Something went wrong: {type(e).__name__}. Please try again."
        return {"answer": msg, "steps": [f"error: {str(e)[:200]}"], "tools_used": []}


# --- Sidebar ------------------------------------------------------------------------------

with st.sidebar:
    st.header("GitLab Handbook Assistant")
    st.write("Answers questions from the public GitLab handbook and a **fictional** HR "
             "database. Every answer cites its sources.")
    st.subheader("Try asking")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
    from config import get_settings

    st.caption(f"Model: `{get_settings().llm_model}` on Groq")

# --- Chat -------------------------------------------------------------------------------------

st.title("💬 Ask the handbook")
st.session_state.setdefault("messages", [])

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("result"):
            render_result(msg["result"])

question = st.chat_input("Ask about policies, benefits, people or teams…")
question = question or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook…"):
            result = run_agent(question)
        st.markdown(result["answer"])
        render_result(result)
    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "result": result})
