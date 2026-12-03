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
.hero { position: relative; overflow: hidden; padding: 1.8rem 2rem; border-radius: 20px; margin-bottom: 1rem;
        background: linear-gradient(120deg, #fffdfa 0%, #f2eade 100%); border: 1px solid #e3d6c1;
        box-shadow: 0 12px 30px rgba(54, 57, 42, .07); }
.hero::after { content: ""; position: absolute; top: -5rem; right: -2rem; width: 16rem; height: 16rem;
                border: 1px solid rgba(183, 71, 37, .16); border-radius: 50%;
                box-shadow: 0 0 0 1.2rem rgba(183, 71, 37, .04), 0 0 0 2.4rem rgba(183, 71, 37, .025);
                pointer-events: none; }
.hero-kicker { color: #9a4328; font-size: .72rem; font-weight: 700; letter-spacing: .14em;
               text-transform: uppercase; }
.hero-title { margin-top: .45rem; color: #1b3c35; font-family: Georgia, serif; font-size: 2.35rem;
              font-weight: 700; letter-spacing: -.035em; line-height: 1.12; }
.hero-sub { max-width: 42rem; margin-top: .55rem; color: #52635b; font-size: 1rem; line-height: 1.55; }
.hero-note { margin-top: 1rem; color: #9a4328; font-size: .84rem; font-weight: 600; }
.pills { display: flex; flex-wrap: wrap; gap: .55rem; margin: .35rem 0 1.4rem; }
.pill { display: inline-flex; gap: .35rem; align-items: center; padding: .38rem .8rem; border-radius: 999px;
        background: #fffdfa; border: 1px solid #e3d6c1; color: #40564d; font-size: .82rem; }
.pill.ready { background: #e9f1e8; border-color: #c8d9c6; color: #285d46; }
.pill.idle { background: #fff4e4; border-color: #ecd7b6; color: #80511f; }
.step-card { height: 100%; padding: 1.15rem 1.2rem; border-radius: 16px; background: #fffdfa;
             border: 1px solid #e7ded1; box-shadow: 0 6px 18px rgba(54, 57, 42, .04); }
.step-number { color: #b94725; font-family: Georgia, serif; font-size: .86rem; font-weight: 700; }
.step-card strong { display: block; margin-top: .45rem; color: #1b3c35; font-size: 1rem; }
.step-card p { margin: .35rem 0 0; color: #59665f; font-size: .88rem; line-height: 1.5; }
.source-card { padding: .85rem 1rem; margin: .5rem 0; border-radius: 14px; background: #fffdfa;
               border: 1px solid #e7ded1; }
.source-head { color: #334940; font-size: .88rem; }
.source-id { color: #a44327; font-weight: 700; }
.chip { padding: .08rem .5rem; border-radius: 999px; border: 1px solid #d6c6ab; color: #755a34;
        font-size: .7rem; margin-left: .35rem; }
.chip.cited { background: #e8f0e5; color: #285d46; border-color: #c8d9c6; }
.score { color: #69756e; font-size: .78rem; margin-left: .45rem; }
.snippet { white-space: pre-wrap; margin-top: .5rem; padding-left: .75rem; border-left: 3px solid #c57a4c;
           color: #59665f; font-size: .87rem; line-height: 1.55; }
.source-card details summary { cursor: pointer; color: #9a4328; font-size: .82rem; margin-top: .45rem; }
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
        st.image(str(config.LOGO_PATH), width=60, alt="PDF Intelligence document and chat logo")
    st.markdown(f"### {config.APP_NAME}")
    st.caption(config.APP_TAGLINE)


def render_api_key_section() -> None:
    has_key = bool(config.get_api_key())
    with st.expander("Gemini API key", expanded=not has_key, icon=":material/key:"):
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
    st.subheader("Upload PDFs", icon=":material/upload_file:")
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
        st.markdown(f"#### Documents ({len(ss.documents)} · {total_pages} pages)")
        for doc_hash, d in list(ss.documents.items()):
            left, right = st.columns([5, 1])
            left.markdown(
                f"**{safe_md(d.doc_name)}**  \n"
                f"{d.num_pages} pages · {format_file_size(d.size_bytes)} · {d.chunk_count} chunks"
            )
            if d.empty_pages:
                left.caption(f"⚠️ {len(d.empty_pages)} page(s) without text")
            if right.button("", key=f"rm_{doc_hash}", icon=":material/delete:", help="Remove this document"):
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
    with st.expander("Settings", icon=":material/tune:"):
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
    st.subheader("Actions", icon=":material/bolt:")
    if st.button("Clear chat", icon=":material/refresh:"):
        ss.chat.clear()
        st.rerun()
    if st.button("Remove all documents", icon=":material/delete_sweep:", disabled=not ss.documents):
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
        f'<div class="hero"><div class="hero-kicker">Your personal PDF research desk</div>'
        f'<div class="hero-title">{html.escape(config.APP_NAME)}</div>'
        f'<div class="hero-sub">{html.escape(config.APP_TAGLINE)} · answers grounded in your PDFs, with page-level sources</div>'
        f'<div class="hero-note">Read less. Find the exact passage.</div></div>',
        unsafe_allow_html=True,
    )


def render_status_bar() -> None:
    docs = st.session_state.documents
    pages = sum(d.num_pages for d in docs.values())
    chunks = sum(d.chunk_count for d in docs.values())
    state = '<span class="pill ready">● Library ready</span>' if docs else '<span class="pill idle">○ Add your first document</span>'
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
        c1.markdown(
            '<div class="step-card"><span class="step-number">01 / COLLECT</span>'
            '<strong>Bring your library</strong><p>Add one or more PDFs from the sidebar.</p></div>',
            unsafe_allow_html=True,
        )
        c2.markdown(
            '<div class="step-card"><span class="step-number">02 / EXPLORE</span>'
            '<strong>Ask naturally</strong><p>Find key details with questions and follow-ups.</p></div>',
            unsafe_allow_html=True,
        )
        c3.markdown(
            '<div class="step-card"><span class="step-number">03 / VERIFY</span>'
            '<strong>Trace every answer</strong><p>Open the sources to see the exact page and passage.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown("##### Try asking")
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
