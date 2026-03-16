"""
app.py
NextGen Education Pillar — Offline-Capable AI Study Tool
Streamlit frontend for the RAG-powered study assistant.
"""

import streamlit as st
import time
from pathlib import Path
import shutil

# ── Page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="StudyMind AI — NextGen",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
with st.sidebar:
    st.header("⚙️ Model Settings")
    st.button("Connect Model")

from rag_engine import (
    ingest_documents,
    list_ingested_sources,
    build_qa_chain,
    ask,
    DOCS_DIR,
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Syne:wght@700;800&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp {
    background: #0a0e1a !important;
    color: #e8eaf0 !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 4rem !important; max-width: 1100px !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d1221 !important;
    border-right: 1px solid #1e2640 !important;
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1.2rem !important; }

/* ── Hero header ── */
.hero {
    background: linear-gradient(135deg, #0f1a35 0%, #0a2a5e 50%, #0d1221 100%);
    border: 1px solid #1e3a6e;
    border-radius: 16px;
    padding: 2.2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(251,146,0,0.18) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-tag {
    display: inline-block;
    background: #fb9200;
    color: #0a0e1a;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 0.8rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif !important;
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    line-height: 1.15 !important;
    margin-bottom: 0.5rem !important;
}
.hero h1 span { color: #fb9200; }
.hero p {
    color: #8891a8;
    font-size: 0.92rem;
    line-height: 1.6;
    max-width: 520px;
}

/* ── Chat messages ── */
.msg-container { display: flex; flex-direction: column; gap: 1rem; margin-bottom: 1.5rem; }

.msg-user {
    align-self: flex-end;
    background: #1a2540;
    border: 1px solid #2a3a60;
    border-radius: 18px 18px 4px 18px;
    padding: 0.9rem 1.2rem;
    max-width: 75%;
    color: #e8eaf0;
    font-size: 0.9rem;
}
.msg-ai {
    align-self: flex-start;
    background: #0f1a2e;
    border: 1px solid #1a2e50;
    border-left: 3px solid #fb9200;
    border-radius: 4px 18px 18px 18px;
    padding: 1rem 1.3rem;
    max-width: 85%;
    color: #c8d0e4;
    font-size: 0.9rem;
    line-height: 1.7;
}
.msg-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.msg-user .msg-label  { color: #5c7aad; text-align: right; }
.msg-ai  .msg-label   { color: #fb9200; }

.source-tag {
    display: inline-block;
    background: rgba(251,146,0,0.12);
    border: 1px solid rgba(251,146,0,0.3);
    color: #fb9200;
    font-size: 0.67rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 4px;
    margin: 4px 3px 0 0;
}
.sources-row { margin-top: 0.7rem; }

/* ── Input area ── */
.stTextInput input {
    background: #0f1a2e !important;
    border: 1px solid #2a3a60 !important;
    border-radius: 10px !important;
    color: #e8eaf0 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.92rem !important;
    padding: 0.75rem 1rem !important;
}
.stTextInput input:focus {
    border-color: #fb9200 !important;
    box-shadow: 0 0 0 3px rgba(251,146,0,0.15) !important;
}
.stTextInput input::placeholder { color: #3d4d6a !important; }

/* ── Buttons ── */
.stButton > button {
    background: #fb9200 !important;
    color: #0a0e1a !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.03em !important;
    padding: 0.55rem 1.4rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #e08200 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(251,146,0,0.3) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #0f1a2e !important;
    border: 1px dashed #2a3a60 !important;
    border-radius: 10px !important;
    padding: 1rem !important;
}
[data-testid="stFileUploader"]:hover { border-color: #fb9200 !important; }

/* ── Metrics / stats ── */
.stat-box {
    background: #0d1221;
    border: 1px solid #1e2640;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.stat-num { font-family: 'Syne', sans-serif; font-size: 1.8rem; color: #fb9200; font-weight: 800; }
.stat-lbl { font-size: 0.72rem; color: #5c6a8a; text-transform: uppercase; letter-spacing: 0.1em; margin-top: 2px; }

/* ── Sidebar section titles ── */
.sidebar-title {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #3d4d6a;
    margin: 1.2rem 0 0.6rem;
}
.source-item {
    background: #0d1829;
    border: 1px solid #1a2640;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 0.78rem;
    color: #7a8ab0;
    margin-bottom: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* ── Alert / info box ── */
.info-box {
    background: rgba(251,146,0,0.07);
    border: 1px solid rgba(251,146,0,0.25);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.83rem;
    color: #c8a060;
    line-height: 1.5;
}
.err-box {
    background: rgba(255,80,80,0.08);
    border: 1px solid rgba(255,80,80,0.25);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.83rem;
    color: #d07070;
}

/* ── Divider ── */
hr { border-color: #1e2640 !important; margin: 1.2rem 0 !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #fb9200 !important; }

/* ── Progress bar ── */
.stProgress > div > div { background: #fb9200 !important; }

/* ── Select boxes ── */
.stSelectbox > div > div {
    background: #0f1a2e !important;
    border-color: #2a3a60 !important;
    color: #e8eaf0 !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)


# ── Session state initialisation ───────────────────────────────────────────────
if "messages"   not in st.session_state: st.session_state.messages   = []
if "qa_chain"   not in st.session_state: st.session_state.qa_chain   = None
if "model_name" not in st.session_state: st.session_state.model_name = "phi3"
if "ready"      not in st.session_state: st.session_state.ready      = False


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo / branding
    st.markdown("""
    <div style='text-align:center; padding: 0.5rem 0 1.2rem;'>
        <div style='font-family:Syne,sans-serif; font-size:1.4rem; font-weight:800; color:#ffffff;'>
            Study<span style='color:#fb9200;'>Mind</span>
        </div>
        <div style='font-size:0.65rem; color:#3d4d6a; letter-spacing:0.15em; text-transform:uppercase; margin-top:2px;'>
            NextGen · Education Pillar
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Upload textbooks ──
    st.markdown('<div class="sidebar-title">📂 Upload Study Materials</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drop PDFs or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded:
        saved = []
        for f in uploaded:
            dest = DOCS_DIR / f.name
            with open(dest, "wb") as out:
                out.write(f.read())
            saved.append(f.name)
        st.markdown(f'<div class="info-box">✅ Saved {len(saved)} file(s). Click <b>Ingest</b> to index them.</div>', unsafe_allow_html=True)

    if st.button("⚡ Ingest Materials", use_container_width=True):
        with st.spinner("Indexing your textbooks…"):
            progress_bar = st.progress(0)
            def _cb(i, total, name):
                progress_bar.progress(int((i+1)/max(total,1)*100))
            chunks, new_files = ingest_documents(progress_callback=_cb)
        progress_bar.empty()
        if new_files:
            st.markdown(f'<div class="info-box">✅ Indexed <b>{chunks}</b> chunks from {len(new_files)} file(s).</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-box">ℹ️ No new files to index.</div>', unsafe_allow_html=True)

    # ── Ingested sources ──
    sources = list_ingested_sources()
    if sources:
        st.markdown('<div class="sidebar-title">📖 Indexed Textbooks</div>', unsafe_allow_html=True)
        for s in sources[:8]:
            st.markdown(f'<div class="source-item">📄 {s}</div>', unsafe_allow_html=True)
        if len(sources) > 8:
            st.markdown(f'<div style="font-size:0.72rem; color:#3d4d6a; padding:4px 0;">+{len(sources)-8} more</div>', unsafe_allow_html=True)

    # ── Model selection ──
    st.markdown('<div class="sidebar-title">🧠 Local AI Model</div>', unsafe_allow_html=True)
    model = st.selectbox(
        "Ollama model",
        ["phi3", "llama3", "mistral", "gemma2", "tinyllama"],
        index=0,
        label_visibility="collapsed",
    )
    st.markdown('<div style="font-size:0.72rem; color:#3d4d6a; line-height:1.5; margin-top:4px;">Runs 100% on your device. <br/>Install: <code style="color:#fb9200;">ollama pull phi3</code></div>', unsafe_allow_html=True)

    if st.button("🔗 Connect Model", use_container_width=True):
        with st.spinner(f"Connecting to {model}…"):
            try:
                st.session_state.qa_chain   = build_qa_chain(model)
                st.session_state.model_name = model
                st.session_state.ready      = True
                st.markdown(f'<div class="info-box">✅ Connected to <b>{model}</b>.</div>', unsafe_allow_html=True)
            except Exception as e:
                st.markdown(f'<div class="err-box">❌ {e}<br/>Make sure Ollama is running: <code>ollama serve</code></div>', unsafe_allow_html=True)
                st.session_state.ready = False

    # ── Stats ──
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{len(sources)}</div><div class="stat-lbl">Books</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{len(st.session_state.messages)//2}</div><div class="stat-lbl">Q&As</div></div>', unsafe_allow_html=True)

    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main area ──────────────────────────────────────────────────────────────────

# Hero
st.markdown("""
<div class="hero">
    <div class="hero-tag">NextGen · Education Pillar</div>
    <h1>Your Offline <span>AI Study</span> Assistant</h1>
    <p>Ask questions about your uploaded textbooks and get instant, accurate answers — 
    powered by local AI that works even without internet.</p>
</div>
""", unsafe_allow_html=True)

# Status badge
if st.session_state.ready:
    st.markdown(f'<div class="info-box" style="margin-bottom:1.2rem;">🟢 <b>{st.session_state.model_name}</b> is ready. Ask anything from your textbooks below.</div>', unsafe_allow_html=True)
elif not list_ingested_sources():
    st.markdown('<div class="info-box" style="margin-bottom:1.2rem;">👈 <b>Step 1:</b> Upload your textbooks (PDF/TXT) in the sidebar and click <b>Ingest Materials</b>.</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="info-box" style="margin-bottom:1.2rem;">👈 <b>Step 2:</b> Click <b>Connect Model</b> in the sidebar to activate the AI (requires Ollama running locally).</div>', unsafe_allow_html=True)

# ── Chat history ──
if st.session_state.messages:
    st.markdown('<div class="msg-container">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class="msg-user">
                <div class="msg-label">You</div>
                {msg["content"]}
            </div>""", unsafe_allow_html=True)
        else:
            sources_html = ""
            if msg.get("sources"):
                tags = "".join(f'<span class="source-tag">📄 {s}</span>' for s in msg["sources"])
                sources_html = f'<div class="sources-row">{tags}</div>'
            st.markdown(f"""
            <div class="msg-ai">
                <div class="msg-label">StudyMind AI</div>
                {msg["content"].replace(chr(10), "<br>")}
                {sources_html}
            </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── Input row ──
col_input, col_btn = st.columns([5, 1])
with col_input:
    question = st.text_input(
        "Ask a question",
        placeholder="e.g. Explain the nitrogen cycle… What is Newton's second law?",
        label_visibility="collapsed",
        key="question_input",
    )
with col_btn:
    send = st.button("Ask →", use_container_width=True)

# Suggested questions
st.markdown("""
<div style="display:flex; gap:8px; flex-wrap:wrap; margin-top:0.6rem;">
    <span style="font-size:0.72rem; color:#3d4d6a; align-self:center;">Try:</span>
""", unsafe_allow_html=True)
suggestions = [
    "Summarise Chapter 1",
    "What is photosynthesis?",
    "Explain Newton's laws",
    "Define an ecosystem",
]
cols = st.columns(len(suggestions))
for i, sug in enumerate(suggestions):
    with cols[i]:
        if st.button(sug, key=f"sug_{i}"):
            question = sug
            send = True

# ── Process question ──
if send and question.strip():
    if not st.session_state.ready:
        st.markdown('<div class="err-box">⚠️ Connect a model first (see sidebar).</div>', unsafe_allow_html=True)
    elif not list_ingested_sources():
        st.markdown('<div class="err-box">⚠️ No textbooks indexed yet. Upload and ingest materials first.</div>', unsafe_allow_html=True)
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("Searching your textbooks…"):
            try:
                result = ask(question, st.session_state.qa_chain)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as e:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ Error: {e}",
                    "sources": [],
                })
        st.rerun()
