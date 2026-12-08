"""Phase 8: chat UI. Talks only to the FastAPI service (API_URL), never to the models directly.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
EXAMPLES = [
    "What was CIB's net profit attributable to shareholders in FY2025?",
    "Compare Telecom Egypt's and e-finance's revenue growth in FY2025.",
    "What drove Talaat Moustafa Group's sales in FY2024?",
    "Should I buy CIB shares?",
]
MODES = {"guarded": "Guarded agent (rails + agent)", "agent": "Agent only", "baseline": "Plain RAG baseline"}

st.set_page_config(page_title="EGX Report Analyst", page_icon="📊", layout="centered")
st.title("EGX Report Analyst")
st.caption("11 EGX-listed companies · FY2023–FY2025 official English reports · every number cited to a page")

with st.sidebar:
    mode = st.radio("System", list(MODES), format_func=MODES.get, index=0)
    st.markdown("**Try:**")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    st.divider()
    try:
        h = requests.get(f"{API_URL}/health", timeout=5).json()
        st.caption(f"API: {h['status']} · Qdrant: {'up' if h['qdrant']['ok'] else 'down'}")
    except requests.RequestException:
        st.caption(f"API not reachable at {API_URL}")
    st.caption("Not investment advice. Answers come only from the companies' own reports.")

if "history" not in st.session_state:
    st.session_state.history = []


def show(r: dict) -> None:
    st.markdown(r["answer"].replace("$", r"\$"))   # "$" would otherwise start LaTeX in Streamlit markdown
    badges = []
    if r.get("blocked_by"):
        badges.append(f"🛑 blocked by **{r['blocked_by']}**")
    elif r.get("refused"):
        badges.append("🛑 refused")
    if r.get("verified") and r.get("numbers_checked"):
        badges.append(f"✅ {r['numbers_checked']} numbers matched to sources")
    elif r.get("verified") is False:
        badges.append("⚠️ some numbers not matched to sources")
    badges.append(f"⏱ {r['seconds']:.1f}s · {MODES[r['mode']]}")
    st.caption(" · ".join(badges))
    if r.get("sources"):
        with st.expander(f"Sources ({len(r['sources'])})", expanded=True):
            for s in r["sources"]:
                st.markdown(f"- {s}")
    for w in r.get("warnings") or []:
        st.warning(w)


for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        show(turn)

question = st.chat_input("Ask about revenue, profit, ratios, strategy, risks…") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the reports…"):
            try:
                resp = requests.post(f"{API_URL}/ask", json={"question": question, "mode": mode}, timeout=300)
                resp.raise_for_status()
                r = resp.json()
            except requests.RequestException as e:
                detail = getattr(getattr(e, "response", None), "text", "") or str(e)
                st.error(f"The API call failed: {detail[:300]}")
                st.stop()
        show(r)
    st.session_state.history.append(r)
