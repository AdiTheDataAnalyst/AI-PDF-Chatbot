"""
PDF Intelligence – Chat with Your Documents
Streamlit entry point:  streamlit run app.py
"""
import sys

# Optional: Streamlit Cloud images with an old SQLite can break ChromaDB.
# If `pysqlite3-binary` is installed, use it (see README > Troubleshooting).
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import hashlib
import html
import logging
import re
import uuid

import streamlit as st

import config
from src.chat_manager import ChatManager
from src.errors import PDFIntelligenceError, redact_secrets
from src.pdf_processor import extract_pdf, format_file_size
from src.rag_pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

st.set_page_config(
    page_title=f"{config.APP_NAME} – {config.APP_TAGLINE}",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXAMPLE_QUESTIONS = [
    "Summarize the main points of my documents.",
    "What are the key findings or conclusions?",
    "List important dates, numbers or deadlines mentioned.",
    "Which topics does each document cover?",
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, [class*="st-"] { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp { background: radial-gradient(1100px 600px at 12% -8%, #16275a 0%, #0a1128 55%); }
#MainMenu, footer { visibility: hidden; }
section[data-testid="stSidebar"] { background: #0c1531; border-right: 1px solid #1d2c5c; }
section[data-testid="stSidebar"] .stButton > button { width: 100%; }
.stButton > button { border-radius: 10px; border: 1px solid #2a4088; background: #12214d; color: #e6edf7; }
.stButton > button:hover { border-color: #3b82f6; color: #ffffff; background: #17306e; }
.hero { padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: .8rem;
        background: linear-gradient(135deg, #12255a 0%, #1d4ed8 140%); border: 1px solid #2f4fa8; }
.hero-title { font-size: 2rem; font-weight: 800; letter-spacing: -.02em; color: #fff; }
.hero-sub { color: #bcd0ff; margin-top: .2rem; }
.pills { display: flex; flex-wrap: wrap; gap: .5rem; margin: .2rem 0 1rem 0; }
.pill { padding: .25rem .7rem; border-radius: 999px; background: #111d44; border: 1px solid #263a78;
        color: #cfe0ff; font-size: .82rem; }
.pill.ready { border-color: #1f9d6b; color: #7ff0bd; }
.pill.idle { border-color: #b7791f; color: #f6d28b; }
.step-card { padding: 1rem 1.1rem; border-radius: 14px; background: #101b40; border: 1px solid #22346e; height: 100%; }
.step-card b { color: #7fb0ff; }
[data-testid="stChatMessage"] { background: #101b40; border: 1px solid #22346e; border-radius: 14px; padding: .9rem 1rem; }
.source-card { padding: .7rem .9rem; margin: .4rem 0; border-radius: 12px; background: #0c1736; border: 1px solid #24397a; }
.source-head { font-size: .88rem; color: #dbe7ff; }
.source-id { color: #7fb0ff; font-weight: 700; }
.chip { font-size: .7rem; padding: .05rem .5rem; border-radius: 999px; border: 1px solid #3b82f6; color: #9cc2ff; margin-left: .3rem; }
.chip.cited { background: #1d4ed8; color: #fff; border-color: #1d4ed8; }
.score { color: #8da2d6; font-size: .78rem; margin-left: .4rem; }
.snippet { white-space: pre-wrap; margin-top: .45rem; font-size: .84rem; color: #b9c8ec;
           border-left: 3px solid #2f55c4; padding-left: .7rem; }
.source-card details summary { cursor: pointer; color: #7fb0ff; font-size: .8rem; margin-top: .4rem; }
</style>
"""


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def safe_md(text: str) -> str:
    """Escape Markdown characters so file names cannot inject formatting/links."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~<])", r"\\\1", text)


def init_session() -> None:
    """Create per-browser-session state (documents, chat, settings, private session id)."""
    ss = st.session_state
    ss.setdefault("session_id", uuid.uuid4().hex)  # names this session's private vector collection
    ss.setdefault("chat", ChatManager())
    ss.setdefault("documents", {})  # doc_hash -> IngestResult
    ss.setdefault("seen_file_ids", set())
    ss.setdefault("upload_log", [])  # (file name, level, message)
    ss.setdefault("uploader_key", 0)
    ss.setdefault("user_api_key", "")
    ss.setdefault("pipeline", None)
    ss.setdefault("pipeline_fp", None)
    ss.setdefault("chunk_size", config.CHUNK_SIZE)
    ss.setdefault("chunk_overlap", config.CHUNK_OVERLAP)
    ss.setdefault("top_k", config.TOP_K)
    ss.setdefault("min_score", config.MIN_SIMILARITY)


def get_active_api_key() -> str:
    """Key typed in the sidebar wins; otherwise .env / environment / Streamlit secrets."""
    return st.session_state.user_api_key.strip() or config.get_api_key()


def get_pipeline(api_key: str):
    """Create (or reuse) this session's RAG pipeline. Returns None without a key."""
    ss = st.session_state
    if not api_key:
        ss.pipeline, ss.pipeline_fp = None, None
        return None
    fingerprint = hashlib.sha256(api_key.encode()).hexdigest()[:16]  # never store/show the key itself
    if ss.pipeline is None or ss.pipeline_fp != fingerprint:
        try:
            ss.pipeline = RAGPipeline.from_api_key(api_key, ss.session_id)
            ss.pipeline_fp = fingerprint
        except PDFIntelligenceError as exc:
            st.sidebar.error(exc.user_message)
            return None
    return ss.pipeline


def sync_documents_with_store(pipeline) -> None:
    """If the server dropped an idle session's index, forget the stale document list."""
    ss = st.session_state
    if pipeline and ss.documents:
        try:
            if pipeline.store.count() == 0:
                ss.documents.clear()
                ss.uploader_key += 1
                ss.upload_log.append(("Session", "warning", "Your document index expired. Please upload your PDFs again."))
        except PDFIntelligenceError:
            pass


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
def render_brand() -> None:
    if config.LOGO_PATH.exists():
        st.image(str(config.LOGO_PATH), width=72)
    st.markdown(f"### {config.APP_NAME}")
    st.caption(config.APP_TAGLINE)


def render_api_key_section() -> None:
    has_key = bool(config.get_api_key())
    with st.expander("🔑 Gemini API key", expanded=not has_key):
        if has_key and not st.session_state.user_api_key:
            st.success("API key loaded from your .env / secrets.")
        st.text_input(
            "Use your own key (optional)",
            type="password",
            key="user_api_key",
            help="Kept only in this browser session's memory. Never stored or logged.",
            placeholder="AIza…",
        )
        st.caption("Get a free key at [Google AI Studio](https://aistudio.google.com/apikey).")


def process_uploads(uploaded_files, pipeline) -> None:
    """Validate, extract, chunk, embed and index every newly uploaded PDF."""
    ss = st.session_state

    def file_id(f):
        return getattr(f, "file_id", None) or f"{f.name}:{f.size}"

    new_files = [f for f in uploaded_files if file_id(f) not in ss.seen_file_ids]
    if not new_files:
        return

    with st.status("Processing documents…", expanded=True) as status:
        for f in new_files:
            ss.seen_file_ids.add(file_id(f))
            st.write(f"📄 {f.name}")
            try:
                if len(ss.documents) >= config.MAX_FILES:
                    ss.upload_log.append((f.name, "error", f"Limit of {config.MAX_FILES} documents reached."))
                    continue
                doc = extract_pdf(f.name, f.getvalue())
                result = pipeline.add_document(doc, ss.chunk_size, ss.chunk_overlap)
                if result.skipped_duplicate:
                    ss.upload_log.append((f.name, "info", "This file is already indexed."))
                    continue
                ss.documents[result.doc_hash] = result
                if result.empty_pages:
                    msg = f"Indexed {result.chunk_count} chunks ({len(result.empty_pages)} page(s) had no text)."
                    ss.upload_log.append((f.name, "warning", msg))
                else:
                    ss.upload_log.append((f.name, "success", f"Indexed {result.chunk_count} chunks."))
            except PDFIntelligenceError as exc:
                ss.upload_log.append((f.name, "error", exc.user_message))
            except Exception as exc:  # never crash the app on a bad file
                logger.error("Unexpected upload error: %s", redact_secrets(repr(exc)))
                ss.upload_log.append((f.name, "error", "Unexpected error while processing this file."))
        status.update(label="Processing finished", state="complete", expanded=False)


def render_documents_section(pipeline) -> None:
    ss = st.session_state
    st.markdown("#### 📤 Upload PDFs")
    uploaded = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
        disabled=pipeline is None,
        help=f"Up to {config.MAX_FILES} files, {config.MAX_FILE_SIZE_MB} MB each. Scanned (image-only) PDFs are not supported.",
    )
    if uploaded and pipeline:
        process_uploads(uploaded, pipeline)

    icons = {"success": "✅", "warning": "⚠️", "error": "❌", "info": "ℹ️"}
    for name, level, message in ss.upload_log[-6:]:
        st.caption(f"{icons.get(level, '•')} **{safe_md(name)}** – {safe_md(message)}")

    if ss.documents:
        total_pages = sum(d.num_pages for d in ss.documents.values())
        st.markdown(f"#### 📚 Documents ({len(ss.documents)} · {total_pages} pages)")
        for doc_hash, d in list(ss.documents.items()):
            left, right = st.columns([5, 1])
            left.markdown(
                f"**{safe_md(d.doc_name)}**  \n"
                f"{d.num_pages} pages · {format_file_size(d.size_bytes)} · {d.chunk_count} chunks"
            )
            if d.empty_pages:
                left.caption(f"⚠️ {len(d.empty_pages)} page(s) without text")
            if right.button("🗑️", key=f"rm_{doc_hash}", help="Remove this document"):
                try:
                    pipeline.remove_document(doc_hash)
                except PDFIntelligenceError as exc:
                    st.error(exc.user_message)
                    continue
                ss.documents.pop(doc_hash, None)
                ss.uploader_key += 1  # resets the uploader so the file is not re-added
                ss.upload_log.append((d.doc_name, "info", "Removed."))
                st.rerun()


def render_settings_section() -> None:
    ss = st.session_state
    with st.expander("⚙️ Settings"):
        st.slider("Chunk size (characters)", 300, 2000, step=100, key="chunk_size")
        max_overlap = ss.chunk_size // 2
        ss.chunk_overlap = min(ss.chunk_overlap, max_overlap)
        st.slider("Chunk overlap", 0, max_overlap, step=50, key="chunk_overlap")
        st.caption("Chunk settings apply to newly uploaded documents.")
        st.slider("Passages retrieved per question", 1, 10, key="top_k")
        st.slider("Minimum relevance", 0.0, 0.8, step=0.05, key="min_score",
                  help="Passages scoring below this are ignored. Raise it for stricter answers.")
        st.caption(f"Answer model: `{config.GEMINI_MODEL}`  \nEmbeddings: `{config.EMBEDDING_MODEL}` ({config.EMBEDDING_DIM}-dim)")


def render_actions_section(pipeline) -> None:
    ss = st.session_state
    st.markdown("#### 🧰 Actions")
    if st.button("🧹 Clear chat"):
        ss.chat.clear()
        st.rerun()
    if st.button("🗑️ Remove all documents", disabled=not ss.documents):
        try:
            pipeline.clear_documents()
        except PDFIntelligenceError as exc:
            st.error(exc.user_message)
        else:
            ss.documents.clear()
            ss.upload_log.clear()
            ss.chat.clear()
            ss.uploader_key += 1
            st.rerun()


# ----------------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------------
def render_hero() -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-title">📄 {config.APP_NAME}</div>'
        f'<div class="hero-sub">{config.APP_TAGLINE} · answers grounded in your PDFs, with page-level sources</div></div>',
        unsafe_allow_html=True,
    )


def render_status_bar() -> None:
    docs = st.session_state.documents
    pages = sum(d.num_pages for d in docs.values())
    chunks = sum(d.chunk_count for d in docs.values())
    state = '<span class="pill ready">● Ready</span>' if docs else '<span class="pill idle">○ Waiting for documents</span>'
    st.markdown(
        f'<div class="pills">{state}<span class="pill">📚 {len(docs)} document(s)</span>'
        f'<span class="pill">📄 {pages} page(s)</span><span class="pill">🧩 {chunks} chunk(s)</span></div>',
        unsafe_allow_html=True,
    )


def render_setup_instructions() -> None:
    st.warning("**No Gemini API key found.** The app needs one to read your documents.")
    st.markdown(
        "1. Create a free key in [Google AI Studio](https://aistudio.google.com/apikey).\n"
        "2. **Local:** put `GEMINI_API_KEY=your_key` in the `.env` file and restart.\n"
        "3. **Streamlit Cloud:** add `GEMINI_API_KEY` under *App settings → Secrets*.\n"
        "4. Or paste a key into the **sidebar → Gemini API key** box."
    )


def render_sources(sources) -> None:
    """Expandable list of the passages behind an answer (document, page, snippet)."""
    with st.expander(f"📎 Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            preview = s.text if len(s.text) <= 300 else s.text[:300].rstrip() + "…"
            full = (
                f"<details><summary>Show full passage</summary><div class='snippet'>{html.escape(s.text)}</div></details>"
                if len(s.text) > 300
                else ""
            )
            chip = '<span class="chip cited">cited</span>' if s.cited else '<span class="chip">retrieved</span>'
            st.markdown(
                f'<div class="source-card"><div class="source-head"><span class="source-id">[{i}]</span> '
                f"<strong>{html.escape(s.doc_name)}</strong> · page {s.page_number}{chip}"
                f'<span class="score">relevance {s.score:.0%}</span></div>'
                f'<div class="snippet">{html.escape(preview)}</div>{full}</div>',
                unsafe_allow_html=True,
            )


def render_message(msg) -> None:
    avatar = "👤" if msg.role == "user" else "📄"
    with st.chat_message(msg.role, avatar=avatar):
        if msg.is_error:
            st.error(msg.content)
            return
        st.markdown(msg.content)
        if msg.sources:
            render_sources(msg.sources)


def handle_question(pipeline, question: str) -> None:
    ss = st.session_state
    chat: ChatManager = ss.chat
    history = chat.recent_history()  # before adding this question
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)
    chat.add_user(question)

    with st.chat_message("assistant", avatar="📄"):
        try:
            with st.spinner("Searching your documents and writing an answer…"):
                result = pipeline.answer(question, history=history, top_k=ss.top_k, min_score=ss.min_score)
        except PDFIntelligenceError as exc:
            st.error(exc.user_message)
            chat.add_error(exc.user_message)
            return
        except Exception as exc:
            logger.error("Unexpected error: %s", redact_secrets(repr(exc)))
            text = "An unexpected error occurred while answering. Please try again."
            st.error(text)
            chat.add_error(text)
            return
        st.markdown(result.answer)
        if result.sources:
            render_sources(result.sources)
        chat.add_assistant(result.answer, result.sources, found=result.found)


def render_welcome(slot) -> str | None:
    """Welcome screen with example questions; returns a clicked example (if any)."""
    clicked = None
    has_docs = bool(st.session_state.documents)
    with slot.container():
        c1, c2, c3 = st.columns(3)
        c1.markdown('<div class="step-card"><b>1 · Upload</b><br>Add one or more PDFs in the sidebar.</div>', unsafe_allow_html=True)
        c2.markdown('<div class="step-card"><b>2 · Ask</b><br>Ask questions in plain language, including follow-ups.</div>', unsafe_allow_html=True)
        c3.markdown('<div class="step-card"><b>3 · Verify</b><br>Open the sources to see the exact document and page.</div>', unsafe_allow_html=True)
        st.markdown("##### 💡 Try asking")
        cols = st.columns(2)
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            if cols[i % 2].button(q, key=f"example_{i}", disabled=not has_docs):
                clicked = q
        if not has_docs:
            st.info("Upload a PDF in the sidebar to get started.")
    return clicked


def render_main(pipeline) -> None:
    render_hero()
    if pipeline is None:
        render_setup_instructions()
        return
    render_status_bar()

    chat: ChatManager = st.session_state.chat
    for msg in chat.messages:
        render_message(msg)

    welcome_slot = st.empty()
    clicked = render_welcome(welcome_slot) if chat.is_empty else None

    has_docs = bool(st.session_state.documents)
    typed = st.chat_input(
        "Ask a question about your documents…" if has_docs else "Upload a PDF to start chatting",
        disabled=not has_docs,
    )
    question = clicked or typed
    if question:
        welcome_slot.empty()
        handle_question(pipeline, question)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session()

    with st.sidebar:
        render_brand()
        render_api_key_section()

    pipeline = get_pipeline(get_active_api_key())
    sync_documents_with_store(pipeline)

    with st.sidebar:
        render_documents_section(pipeline)
        render_settings_section()
        if pipeline is not None:
            render_actions_section(pipeline)

    render_main(pipeline)


main()
