from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import streamlit as st

from rag.config import Settings as RagSettings, get_settings, is_cloud_env

load_dotenv()

st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    :root {
        color-scheme: dark;
        --bg-main: #0e1015;
        --bg-surface: #161922;
        --bg-elevated: #1e2330;
        --border-subtle: #2a3040;
        --border-hover: #3b4459;
        --text-primary: #eceef4;
        --text-secondary: #9ca3b8;
        --accent: #10a37f;
        --accent-hover: #14b88f;
        --accent-soft: rgba(16, 163, 127, 0.14);
        scrollbar-color: #4b5563 #161922;
    }

    @supports not (scrollbar-color: auto) {
        * { scrollbar-width: auto; }
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: #161922; }
        ::-webkit-scrollbar-thumb { background: #4b5563; border-radius: 4px; }
    }

    .stApp {
        background: radial-gradient(circle at 50% 0%, #151a24 0%, var(--bg-main) 60%);
        color: var(--text-primary);
    }

    [data-testid="stSidebar"] {
        background-color: var(--bg-surface);
        border-right: 1px solid var(--border-subtle);
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 920px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    p, li, label, span, div {
        color: var(--text-primary);
    }

    h1, h2, h3 {
        color: #ffffff;
        letter-spacing: -0.02em;
    }

    /* Chat composer & bubbles */
    [data-testid="stChatInput"] textarea {
        background: var(--bg-elevated) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 16px !important;
        font-size: 15px !important;
    }

    [data-testid="stChatInput"] textarea:focus-visible {
        outline: 2px solid var(--accent-hover) !important;
        outline-offset: 1px;
    }

    [data-testid="stChatMessage"] {
        background: transparent !important;
        border: none !important;
        padding: 0.75rem 0.25rem;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: var(--bg-elevated) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 14px;
        padding: 0.85rem 1.1rem;
        margin: 0.35rem 0;
    }

    /* Buttons */
    .stButton > button {
        background: var(--bg-elevated);
        color: var(--text-primary);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        font-weight: 500;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }

    .stButton > button:hover {
        border-color: var(--border-hover);
        background: #252b3b;
    }

    .stButton > button:focus-visible {
        outline: 2px solid var(--accent-hover) !important;
        outline-offset: 2px;
    }

    .stButton > button[kind="primary"] {
        background: var(--accent);
        border-color: var(--accent);
        color: #ffffff;
        font-weight: 600;
    }

    .stButton > button[kind="primary"]:hover {
        background: var(--accent-hover);
        border-color: var(--accent-hover);
    }

    /* Metrics, Tabs, Expanders */
    [data-testid="stMetric"] {
        background: var(--bg-elevated);
        border-radius: 10px;
        border: 1px solid var(--border-subtle);
        padding: 10px 12px;
    }

    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
        width: fit-content;
    }

    .stTabs [aria-selected="true"] {
        background: var(--accent) !important;
        color: #ffffff !important;
        border-radius: 7px;
    }

    .stTabs [data-baseweb="tab"] {
        color: var(--text-secondary) !important;
        padding: 6px 16px;
        font-weight: 500;
    }

    [data-testid="stExpander"] {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px;
    }

    hr {
        border-color: var(--border-subtle) !important;
    }

    /* Custom UI components */
    .top-status-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        margin-bottom: 1rem;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 500;
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        color: var(--text-secondary);
    }

    .status-pill strong {
        color: var(--text-primary);
    }

    .hero-wrap {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
        background: linear-gradient(135deg, #ffffff 0%, #9ce7d3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-sub {
        color: var(--text-secondary);
        font-size: 0.98rem;
        margin-bottom: 1.5rem;
    }

    .doc-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 10px;
        margin-bottom: 6px;
        background: var(--bg-elevated);
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        font-size: 12.5px;
    }

    .doc-name {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        max-width: 175px;
        color: var(--text-primary);
    }

    .doc-count {
        color: var(--text-secondary);
        font-size: 11.5px;
        flex-shrink: 0;
        margin-left: 8px;
    }

    .badge-high {
        background: #0b3324;
        color: #4ade80;
        border: 1px solid #16a34a;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 600;
        display: inline-block;
    }

    .badge-medium {
        background: #33240a;
        color: #fbbf24;
        border: 1px solid #d97706;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 600;
        display: inline-block;
    }

    .badge-low {
        background: #331014;
        color: #f87171;
        border: 1px solid #dc2626;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 600;
        display: inline-block;
    }
</style>
""",
    unsafe_allow_html=True,
)

_CONFIDENCE_ICONS = {
    "high": "✓",
    "medium": "~",
    "low": "!",
}

_STARTER_PROMPTS = [
    ("📄 Summarize documents", "Give a clear executive summary of the uploaded documents."),
    ("🔑 Key takeaways", "What are the 5 most important findings or concepts across the documents?"),
    ("🧩 Methodology & architecture", "Explain the main approach, methodology, or architecture described."),
    ("📊 Limitations & open questions", "What limitations, trade-offs, or future work are mentioned?"),
]


def _get_api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    if key and key.strip():
        return key.strip()
    try:
        secret_val = st.secrets.get("GROQ_API_KEY")
        if secret_val and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:
        pass
    return None


@st.cache_resource(show_spinner=False)
def _get_groq_client(api_key: str):
    import groq

    return groq.Groq(api_key=api_key)


@st.cache_resource(show_spinner=False)
def _get_cached_index(embed_model: str, chroma_mode: str, chroma_path: str, collection_name: str):
    """Load and cache the LlamaIndex VectorStoreIndex lazily on first query."""
    from ingestor import load_existing_index

    return load_existing_index(
        chroma_path=chroma_path,
        chroma_mode=chroma_mode,
        collection_name=collection_name,
        settings=get_settings(),
    )


def _refresh_collection_stats(cfg: RagSettings) -> None:
    from ingestor import get_indexed_files

    files = get_indexed_files(settings=cfg)
    st.session_state.indexed_files = files
    st.session_state.doc_count = sum(files.values())


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"📎 {len(sources)} cited source(s)"):
        for i, src in enumerate(sources, 1):
            conf = str(src.get("confidence", "low")).lower()
            icon = _CONFIDENCE_ICONS.get(conf, "!")
            safe_file = html.escape(str(src.get("file", "Unknown")))
            safe_page = html.escape(str(src.get("page", "?")))
            score = src.get("score", 0.0)
            badge = f'<span class="badge-{conf}">{icon} {conf.upper()}</span>'
            st.markdown(
                f"{badge} &nbsp; **{safe_file}** · Page {safe_page} · Score `{score}`",
                unsafe_allow_html=True,
            )
            snippet = (src.get("text") or "").strip()
            if len(snippet) > 320:
                snippet = snippet[:320].rstrip() + "..."
            st.caption(snippet)
            if i < len(sources):
                st.divider()


def _save_uploaded_files(uploaded_files, data_path: str) -> list[str]:
    target_dir = Path(data_path)
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for f in uploaded_files:
        safe_name = Path(f.name).name
        dest = target_dir / safe_name
        dest.write_bytes(f.getbuffer())
        saved.append(str(dest))
    return saved


def _init_session_state(cfg: RagSettings) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "knowledge_map" not in st.session_state:
        st.session_state.knowledge_map = None
    if "indexed_files" not in st.session_state or "doc_count" not in st.session_state:
        _refresh_collection_stats(cfg)


cfg = get_settings()
api_key = _get_api_key()
llm_ready = bool(api_key)
cloud_mode = is_cloud_env()
_init_session_state(cfg)

with st.sidebar:
    st.markdown("### 🧠 RAG Assistant")
    mode_label = "Cloud · Fast" if cloud_mode else "Local · Persistent"
    st.caption(f"{mode_label} · `{cfg.llm_model}`")

    st.divider()
    st.markdown("**📂 Upload Documents**")
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    saved_paths: list[str] = []
    if uploaded_files:
        saved_paths = _save_uploaded_files(uploaded_files, cfg.data_path)
        st.caption(f"✅ {len(saved_paths)} PDF(s) staged")

    col_idx, col_clr = st.columns(2)
    with col_idx:
        index_clicked = st.button(
            "⚡ Index PDFs",
            use_container_width=True,
            type="primary",
            help="Index newly uploaded PDFs (or all PDFs in data folder if none selected).",
        )
    with col_clr:
        clear_clicked = st.button(
            "🗑️ Clear Index",
            use_container_width=True,
            help="Remove all indexed chunks from ChromaDB.",
        )

    if index_clicked:
        from ingestor import ingest_documents

        with st.spinner(f"Indexing with {cfg.embed_model}..."):
            target_files = saved_paths if saved_paths else None
            index, msg = ingest_documents(
                settings=cfg,
                file_paths=target_files,
                skip_existing=True,
            )
            _get_cached_index.clear()
            _refresh_collection_stats(cfg)
            st.session_state.knowledge_map = None
            if index:
                st.success(msg)
            else:
                st.warning(msg)

    if clear_clicked:
        from ingestor import clear_index

        clear_index(settings=cfg)
        _get_cached_index.clear()
        _refresh_collection_stats(cfg)
        st.session_state.knowledge_map = None
        st.success("Index cleared.")

    st.divider()
    st.markdown("**📊 Knowledge Base**")
    m1, m2 = st.columns(2)
    m1.metric("Chunks", st.session_state.doc_count)
    m2.metric("Documents", len(st.session_state.indexed_files))

    if st.session_state.indexed_files:
        with st.expander(f"📚 Indexed files ({len(st.session_state.indexed_files)})", expanded=True):
            for fname, count in st.session_state.indexed_files.items():
                safe_fname = html.escape(fname)
                st.markdown(
                    f'<div class="doc-item" title="{safe_fname}">'
                    f'<span class="doc-name">📄 {safe_fname}</span>'
                    f'<span class="doc-count">{count} chunks</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

    with st.expander("⚙️ Retrieval Settings"):
        top_k_val = st.slider(
            "Retrieved chunks (Top-K)",
            min_value=1,
            max_value=max(10, cfg.top_k),
            value=cfg.top_k,
        )
        st.caption(f"Embedder: `{cfg.embed_model}`")
        st.caption(f"Storage: `{cfg.chroma_mode}`")

    st.divider()
    if st.button("✨ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()


# Top status bar
llm_status_text = "🟢 Groq Ready" if llm_ready else "🔴 Missing GROQ_API_KEY"
st.markdown(
    f"""
    <div class="top-status-bar">
        <span class="status-pill">{llm_status_text}</span>
        <span class="status-pill">Model: <strong>{html.escape(cfg.llm_model)}</strong></span>
        <span class="status-pill">Embedder: <strong>{html.escape(cfg.embed_model)}</strong></span>
        <span class="status-pill">Indexed: <strong>{len(st.session_state.indexed_files)} file(s) · {st.session_state.doc_count} chunks</strong></span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not llm_ready:
    st.error("`GROQ_API_KEY` not found. Add it to `.env` locally or Streamlit Secrets in the cloud.")

tab_chat, tab_map = st.tabs(["💬 Chat", "🗺️ Knowledge Map"])

with tab_chat:
    if not st.session_state.messages:
        if st.session_state.doc_count > 0:
            hero_sub = (
                f"Ready across {len(st.session_state.indexed_files)} document(s) "
                f"({st.session_state.doc_count} chunks). Ask anything or try a starter prompt:"
            )
        else:
            hero_sub = "Upload one or more PDFs in the sidebar and click ⚡ Index PDFs to begin."

        st.markdown(
            f"""
            <div class="hero-wrap">
                <div class="hero-title">What would you like to explore?</div>
                <div class="hero-sub">{html.escape(hero_sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.doc_count > 0:
            col_a, col_b = st.columns(2)
            for idx, (label, prompt_text) in enumerate(_STARTER_PROMPTS):
                target_col = col_a if idx % 2 == 0 else col_b
                with target_col:
                    if st.button(label, use_container_width=True, key=f"starter_{idx}"):
                        st.session_state.pending_prompt = prompt_text
                        st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                _render_sources(msg["sources"])

    typed_prompt = st.chat_input("Ask anything about your documents...")
    active_prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

    if active_prompt:
        st.session_state.messages.append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            if st.session_state.doc_count == 0:
                answer_text = "⚠️ No documents indexed yet. Upload PDFs in the sidebar and click **⚡ Index PDFs**."
                st.markdown(answer_text)
                st.session_state.messages.append({"role": "assistant", "content": answer_text})
            elif not llm_ready:
                answer_text = "⚠️ Cannot answer without `GROQ_API_KEY` configured."
                st.markdown(answer_text)
                st.session_state.messages.append({"role": "assistant", "content": answer_text})
            else:
                with st.spinner("Searching documents..."):
                    index = _get_cached_index(
                        cfg.embed_model,
                        cfg.chroma_mode,
                        cfg.chroma_path,
                        cfg.chroma_collection,
                    )
                    if index is None:
                        stream, sources = None, []
                    else:
                        from retriever import stream_query_with_sources

                        groq_client = _get_groq_client(api_key)
                        stream, sources = stream_query_with_sources(
                            index,
                            active_prompt,
                            top_k=top_k_val,
                            client=groq_client,
                            settings=cfg,
                        )

                if stream is None:
                    answer_text = "I couldn't find relevant information for that question."
                    st.markdown(answer_text)
                else:
                    answer_text = st.write_stream(stream)
                    if not answer_text:
                        answer_text = "I couldn't find relevant information for that question."
                    _render_sources(sources)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "sources": sources,
                    }
                )

with tab_map:
    st.markdown("### 🗺️ 3D Knowledge Map")
    st.caption(
        "Each dot is a document chunk projected into 3D space and grouped by file. "
        "Click legend entries to filter documents."
    )

    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        build_map_clicked = st.button(
            "🔄 Generate / Refresh Map",
            use_container_width=True,
            type="primary",
        )

    if build_map_clicked:
        with st.spinner("Projecting embeddings into 3D..."):
            from visualizer import build_3d_knowledge_map

            fig, msg = build_3d_knowledge_map(settings=cfg)
            st.session_state.knowledge_map = (fig, msg, st.session_state.doc_count)

    if st.session_state.knowledge_map is not None:
        fig, msg, mapped_count = st.session_state.knowledge_map
        if fig is not None:
            if mapped_count != st.session_state.doc_count:
                st.info("Index changed since this map was built — click **Refresh Map** to update.")
            st.plotly_chart(fig, use_container_width=True)
            st.success(msg)
        else:
            st.warning(msg)
    elif st.session_state.doc_count < 4:
        st.info("Index at least 4 chunks to generate a 3D Knowledge Map.")
