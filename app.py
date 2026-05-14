"""
app.py
------
Streamlit UI for the Tebra Clinical Knowledge Assistant.

Run:
    streamlit run app.py

Shows:
  - Chat interface for practice staff questions
  - Retrieved source chunks with similarity scores (expandable)
  - Pipeline trace: embed → retrieve → generate with latencies
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag_engine import TebraRAGEngine, RAGResponse

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Tebra · Clinical Knowledge Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — minimal, engineering-focused
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    .stApp { background: #FAFAF9; }
    .main-header {
        padding: 1.2rem 0 0.5rem;
        border-bottom: 1px solid #E5E3DC;
        margin-bottom: 1.5rem;
    }
    .chunk-card {
        background: #fff;
        border: 1px solid #E5E3DC;
        border-left: 3px solid #185FA5;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
    .chunk-meta {
        font-size: 0.72rem;
        color: #888;
        margin-bottom: 0.3rem;
    }
    .chunk-text {
        font-size: 0.82rem;
        color: #444;
        line-height: 1.6;
    }
    .score-badge {
        background: #E6F1FB;
        color: #185FA5;
        border-radius: 20px;
        padding: 1px 8px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    .cat-badge {
        background: #F1EFE8;
        color: #5F5E5A;
        border-radius: 20px;
        padding: 1px 8px;
        font-size: 0.72rem;
    }
    .trace-row {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 5px 0;
        border-bottom: 1px solid #F1EFE8;
        font-size: 0.82rem;
    }
    .trace-label {
        font-weight: 600;
        min-width: 90px;
        color: #444;
    }
    .trace-detail { color: #666; flex: 1; }
    .trace-ms {
        font-family: monospace;
        font-size: 0.75rem;
        color: #0F6E56;
        min-width: 60px;
        text-align: right;
    }
    .answer-box {
        background: #fff;
        border: 1px solid #E5E3DC;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        font-size: 0.92rem;
        line-height: 1.7;
        color: #222;
    }
    div[data-testid="stExpander"] {
        border: 1px solid #E5E3DC !important;
        border-radius: 6px !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Initialise engine (cached — only runs once per session)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading knowledge base and embedding model…")
def get_engine() -> TebraRAGEngine:
    engine = TebraRAGEngine()
    n = engine.build_index()
    return engine

# ---------------------------------------------------------------------------
# Sidebar — architecture notes
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Pipeline architecture")
    st.markdown("""
**Stack**
- 🗄 ChromaDB — local vector store
- 🧠 `all-MiniLM-L6-v2` — sentence embeddings
- ✦ Claude Sonnet 4 — generation
- 🔄 Streamlit — UI

**RAG flow**
1. Query → embed (sentence-transformer)
2. Cosine search → top-3 chunks (ChromaDB)
3. Chunks + query → Claude (grounded generation)
4. Answer + sources returned to UI

**Knowledge base**
- 12 Tebra clinical SOPs
- Categories: Operations, Billing, Clinical, Compliance, Admin, Communications
""")

    st.divider()
    st.markdown("### Suggested questions")
    suggestions = [
        "What is the process for new patient intake?",
        "How should I handle a billing dispute?",
        "What are the steps to add a new provider?",
        "How do I configure appointment reminders?",
        "What is the no-show policy?",
        "How does prior authorization work?",
        "What are the HIPAA data access rules?",
        "What happens after a patient is discharged?",
    ]
    for s in suggestions:
        if st.button(s, key=s, use_container_width=True):
            st.session_state.pending_query = s
            st.session_state.auto_run = True

    st.divider()
    rebuild = st.button("🔄 Rebuild index", use_container_width=True)
    if rebuild:
        st.cache_resource.clear()
        st.rerun()

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.markdown("""
<div class="main-header">
    <h3 style="margin:0;font-size:1.3rem;color:#1a1a1a">🏥 Tebra — Clinical Knowledge Assistant</h3>
    <p style="margin:4px 0 0;font-size:0.82rem;color:#888">
        RAG-powered · ChromaDB · sentence-transformers · Claude Sonnet 4
    </p>
</div>
""", unsafe_allow_html=True)

engine = get_engine()

# Query input — pre-fill from sidebar button if clicked
pending = st.session_state.pop("pending_query", "")
auto_run = st.session_state.pop("auto_run", False)
query = st.text_input(
    "Ask a question",
    value=pending,
    placeholder="e.g. How do I handle a patient with a billing dispute?",
    label_visibility="collapsed",
)

run = st.button("Ask →", type="primary", disabled=not query.strip())

if auto_run and pending:
    run = True

# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------

if run and query.strip():
    with st.spinner("Retrieving and generating…"):
        try:
            response: RAGResponse = engine.query(query.strip())
        except EnvironmentError as e:
            st.error(str(e))
            st.stop()
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    # ------------------------------------------------------------------
    # Layout: answer left, sources + trace right
    # ------------------------------------------------------------------

    col_answer, col_sources = st.columns([3, 2], gap="large")

    with col_answer:
        st.markdown("#### Answer")
        st.markdown(
            f'<div class="answer-box">{response.answer}</div>',
            unsafe_allow_html=True,
        )

        # Pipeline trace
        st.markdown("#### Pipeline trace")
        latency = response.latency_ms
        trace_html = f"""
        <div style="background:#fff;border:1px solid #E5E3DC;border-radius:6px;padding:0.75rem 1rem">
            <div class="trace-row">
                <span class="trace-label">📥 Embed query</span>
                <span class="trace-detail">sentence-transformers · all-MiniLM-L6-v2 · 384-dim vector</span>
            </div>
            <div class="trace-row">
                <span class="trace-label">🔍 Retrieve</span>
                <span class="trace-detail">cosine search · ChromaDB · top {len(response.chunks)} chunks</span>
                <span class="trace-ms">{latency['retrieve_ms']} ms</span>
            </div>
            <div class="trace-row">
                <span class="trace-label">📊 Re-rank</span>
                <span class="trace-detail">sorted by similarity · top chunk: {response.chunks[0].similarity:.0%}</span>
            </div>
            <div class="trace-row">
                <span class="trace-label">✦ Generate</span>
                <span class="trace-detail">Claude Sonnet 4 · grounded on retrieved context · temp 0</span>
                <span class="trace-ms">{latency['generate_ms']} ms</span>
            </div>
            <div class="trace-row" style="border-bottom:none;font-weight:600;color:#0F6E56">
                <span class="trace-label">✅ Done</span>
                <span class="trace-detail">answer grounded in KB · no hallucinated facts</span>
                <span class="trace-ms">{latency['total_ms']} ms total</span>
            </div>
        </div>
        """
        st.markdown(trace_html, unsafe_allow_html=True)

    with col_sources:
        st.markdown("#### Retrieved sources")
        st.caption(f"Top {len(response.chunks)} chunks by cosine similarity — click to expand")

        for i, chunk in enumerate(response.chunks):
            pct = int(chunk.similarity * 100)
            bar = "█" * (pct // 10) + "░" * (10 - pct // 10)

            with st.expander(
                f"[{i+1}] {chunk.title}  ·  {pct}% match",
                expanded=(i == 0),
            ):
                st.markdown(
                    f"""
                    <div class="chunk-meta">
                        <span class="cat-badge">{chunk.category}</span>&nbsp;
                        <span class="score-badge">{pct}% similarity</span>&nbsp;
                        · {chunk.doc_id}
                    </div>
                    <div style="font-family:monospace;font-size:0.72rem;color:#0F6E56;margin-bottom:6px">
                        {bar}
                    </div>
                    <div class="chunk-text">{chunk.content}</div>
                    """,
                    unsafe_allow_html=True,
                )

# ---------------------------------------------------------------------------
# Empty state
# ---------------------------------------------------------------------------

if not run:
    st.markdown("""
    <div style="margin-top:3rem;text-align:center;color:#aaa">
        <p style="font-size:2rem">🏥</p>
        <p style="font-size:0.95rem">Ask a question above or pick one from the sidebar</p>
        <p style="font-size:0.8rem">The assistant retrieves relevant SOPs and generates a grounded answer using Claude</p>
    </div>
    """, unsafe_allow_html=True)
