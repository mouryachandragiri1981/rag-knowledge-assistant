from __future__ import annotations

import html
import os
import threading
import time
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from rag.config import Settings as RagSettings, get_settings, is_cloud_env

load_dotenv()

st.set_page_config(page_title="RAG Knowledge Assistant", page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Google+Sans+Flex:wght@300;400;500;600&family=DM+Sans:wght@300;400;500;600&display=swap');
:root{--bg:#131314;--surface:#1e1f20;--elev:#282a2c;--hover:#333537;--line:#2d2f31;
--text:#e3e3e3;--muted:#9aa0a6;--blue:#8ab4f8;--blue-soft:#a8c7fa;}
html,body,.stApp,[data-testid="stMarkdownContainer"],.stButton button,textarea,input{
 font-family:"Google Sans Flex","Google Sans","DM Sans",system-ui,sans-serif;}
.stApp{background:radial-gradient(1100px 560px at 50% 28%,rgba(66,133,244,.16),transparent 62%),var(--bg);color:var(--text);}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer,.stDeployButton{visibility:hidden;}
.block-container{max-width:820px;padding-top:1.2rem;padding-bottom:7rem;}
[data-testid="stSidebar"]{background:#18191a;border-right:1px solid var(--line);}
h1,h2,h3{color:#fff;letter-spacing:-.01em;font-weight:500;}

/* status pills */
.pills{display:flex;justify-content:center;flex-wrap:wrap;gap:8px;margin:.2rem 0 1rem;}
.pill{display:inline-flex;align-items:center;gap:7px;padding:4px 12px;border-radius:999px;
 background:var(--surface);border:1px solid var(--line);color:var(--muted);font-size:12px;}
.dot{width:7px;height:7px;border-radius:50%;display:inline-block;background:#f28b82;}
.dot.ok{background:#81c995;}

/* view switch */
.st-key-viewswitch{display:flex;justify-content:center;}
.st-key-viewswitch button{border-radius:999px !important;}

/* hero */
.hero{text-align:center;padding:3.2rem 1rem .6rem;}
.spark{font-size:2rem;background:linear-gradient(135deg,#4285f4,#9b72cb,#d96570);
 -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:.4rem;}
.hero-title{font-size:2.7rem;font-weight:400;color:var(--text);letter-spacing:-.02em;margin-bottom:.5rem;}
.hero-sub{color:var(--muted);font-size:1rem;margin-bottom:1.4rem;}

/* chat input: one clean pill (no double border, no red ring) */
[data-testid="stBottom"]>div{background:linear-gradient(to top,var(--bg) 62%,transparent);}
[data-testid="stChatInput"]{background:transparent !important;border:none !important;box-shadow:none !important;
 max-width:780px;margin:0 auto;}
[data-testid="stChatInput"]>div{background:var(--surface) !important;border:1px solid var(--line) !important;
 border-radius:30px !important;padding:4px 8px;transition:background .15s,border-color .15s,box-shadow .15s;}
[data-testid="stChatInput"]>div:focus-within{background:var(--elev) !important;border-color:var(--blue) !important;
 box-shadow:0 0 0 3px rgba(138,180,248,.15);}
[data-testid="stChatInput"] textarea{background:transparent !important;border:none !important;box-shadow:none !important;
 color:var(--text) !important;font-size:16px !important;padding:12px 14px !important;}
[data-testid="stChatInputSubmitButton"]{border-radius:50% !important;}

/* suggestion cards */
.st-key-starters .stButton>button{width:100%;min-height:66px;justify-content:flex-start;text-align:left;
 padding:14px 18px;background:var(--surface);border:1px solid var(--line);border-radius:18px;color:var(--text);
 font-size:15px;font-weight:500;transition:transform .15s,background .15s,border-color .15s;}
.st-key-starters .stButton>button:hover{background:var(--elev);border-color:#444746;transform:translateY(-2px);}

/* messages */
[data-testid="stChatMessage"]{background:transparent !important;border:none !important;padding:.55rem 0;}
[data-testid="stChatMessage"] p{font-size:15.5px;line-height:1.75;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){flex-direction:row-reverse;
 margin-left:auto;width:fit-content;max-width:78%;background:var(--elev) !important;border-radius:24px;padding:.7rem 1.2rem;}
[data-testid="stChatMessageAvatarUser"]{display:none;}
[data-testid="stChatMessageAvatarAssistant"]{background:linear-gradient(135deg,#4285f4,#9b72cb,#d96570) !important;color:#fff !important;}

/* buttons */
.stButton>button{background:var(--surface);color:var(--text);border:1px solid var(--line);border-radius:999px;
 font-weight:500;transition:background .15s,border-color .15s;}
.stButton>button:hover{background:var(--elev);border-color:#444746;}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{
 background:var(--blue-soft);color:#062e6f;border-color:var(--blue-soft);font-weight:600;}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{background:#c2d7fb;}

/* sidebar parts */
.side-label{font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:.9rem 0 .4rem;}
.stat-row{display:flex;gap:8px;margin:.3rem 0 .6rem;}
.stat{flex:1;background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:8px 12px;}
.stat b{display:block;font-size:1.35rem;font-weight:500;color:#fff;}
.stat span{font-size:11.5px;color:var(--muted);}
.doc-item{display:flex;justify-content:space-between;align-items:center;padding:7px 11px;margin-bottom:6px;
 background:var(--surface);border:1px solid var(--line);border-radius:12px;font-size:12.5px;}
.doc-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:165px;}
.doc-count{color:var(--muted);font-size:11.5px;margin-left:8px;flex-shrink:0;}
[data-testid="stExpander"]{background:var(--surface);border:1px solid var(--line) !important;border-radius:14px;}
[data-testid="stFileUploaderDropzone"]{background:var(--surface);border:1px dashed #444746 !important;border-radius:14px;}
hr{border-color:var(--line) !important;}

/* confidence badges */
.badge-high,.badge-medium,.badge-low{padding:2px 10px;border-radius:999px;font-size:11px;font-weight:600;display:inline-block;}
.badge-high{background:#0f3a28;color:#81c995;border:1px solid #1e8e3e;}
.badge-medium{background:#3a2c0b;color:#fdd663;border:1px solid #f9ab00;}
.badge-low{background:#3b1517;color:#f28b82;border:1px solid #d93025;}
"""
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)

_ICONS = {"high": "✓", "medium": "~", "low": "!"}
_STARTERS = [
    (":material/description:", "Summarize documents", "Give a clear executive summary of the uploaded documents."),
    (":material/lightbulb:", "Key takeaways", "What are the 5 most important findings or concepts across the documents?"),
    (":material/account_tree:", "Methodology & architecture", "Explain the main approach, methodology, or architecture described."),
    (":material/help:", "Limitations & open questions", "What limitations, trade-offs, or future work are mentioned?"),
]
_AV_BOT, _AV_USER = ":material/auto_awesome:", ":material/person:"


def _get_api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    if key and key.strip():
        return key.strip()
    try:
        val = st.secrets.get("GROQ_API_KEY")
        if val and str(val).strip():
            return str(val).strip()
    except Exception:
        pass
    return None


@st.cache_resource(show_spinner=False)
def _get_groq_client(api_key: str):
    import groq
    return groq.Groq(api_key=api_key)


@st.cache_resource(show_spinner=False)
def _warm_up_models(embed_model: str):
    if os.getenv("DISABLE_MODEL_WARMUP"):
        return None
    """Load the embedding model in the background so the page renders immediately."""
    def _run():
        try:
            from ingestor import get_embed_model
            get_embed_model(settings=get_settings()).get_text_embedding("warm up")
        except Exception:
            pass
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


@st.cache_resource(show_spinner=False)
def _get_cached_index(embed_model: str, chroma_mode: str, chroma_path: str, collection_name: str):
    from ingestor import load_existing_index
    return load_existing_index(chroma_path=chroma_path, chroma_mode=chroma_mode,
                               collection_name=collection_name, settings=get_settings())


def _refresh_stats(cfg: RagSettings) -> None:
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
            badge = f'<span class="badge-{conf}">{_ICONS.get(conf, "!")} {conf.upper()}</span>'
            st.markdown(f"{badge} &nbsp; **{html.escape(str(src.get('file', 'Unknown')))}** · "
                        f"Page {html.escape(str(src.get('page', '?')))} · Score `{src.get('score', 0.0)}`",
                        unsafe_allow_html=True)
            snippet = (src.get("text") or "").strip()
            st.caption(snippet[:320].rstrip() + ("..." if len(snippet) > 320 else ""))
            if i < len(sources):
                st.divider()


def _save_uploaded_files(files, data_path: str) -> list[str]:
    target = Path(data_path)
    target.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        dest = target / Path(f.name).name
        dest.write_bytes(f.getbuffer())
        saved.append(str(dest))
    return saved


cfg = get_settings()
_warm_up_models(cfg.embed_model)
api_key = _get_api_key()
llm_ready = bool(api_key)
cloud_mode = is_cloud_env()

for key, default in (("messages", []), ("pending_prompt", None), ("knowledge_map", None)):
    st.session_state.setdefault(key, default)
if "indexed_files" not in st.session_state:
    _refresh_stats(cfg)

# ───────────── Sidebar ─────────────
top_k_val = cfg.top_k
with st.sidebar:
    if st.button("New chat", icon=":material/edit_square:", use_container_width=True, key="new_chat"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown('<div class="side-label">Documents</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True,
                                label_visibility="collapsed")
    saved_paths: list[str] = []
    if uploaded:
        saved_paths = _save_uploaded_files(uploaded, cfg.data_path)
        st.caption(f"✅ {len(saved_paths)} PDF(s) ready to index")

    c1, c2 = st.columns(2)
    index_clicked = c1.button("Index PDFs", icon=":material/bolt:", use_container_width=True, type="primary")
    clear_clicked = c2.button("Clear", icon=":material/delete:", use_container_width=True)

    if index_clicked:
        from ingestor import ingest_documents
        t0 = time.time()
        with st.status("Indexing documents…", expanded=True) as status:
            st.write("Reading PDFs and embedding chunks (first run also loads the model)…")
            index, msg = ingest_documents(settings=cfg, file_paths=saved_paths or None, skip_existing=True)
            _get_cached_index.clear()
            _refresh_stats(cfg)
            st.session_state.knowledge_map = None
            status.update(label=f"{msg} ({time.time() - t0:.1f}s)",
                          state="complete" if index else "error", expanded=False)
    if clear_clicked:
        from ingestor import clear_index
        clear_index(settings=cfg)
        _get_cached_index.clear()
        _refresh_stats(cfg)
        st.session_state.knowledge_map = None
        st.toast("Index cleared")

    files = st.session_state.indexed_files
    st.markdown('<div class="side-label">Knowledge base</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="stat-row"><div class="stat"><b>{st.session_state.doc_count}</b><span>chunks</span></div>'
                f'<div class="stat"><b>{len(files)}</b><span>files</span></div></div>', unsafe_allow_html=True)
    for fname, count in files.items():
        n = html.escape(fname)
        st.markdown(f'<div class="doc-item" title="{n}"><span class="doc-name">📄 {n}</span>'
                    f'<span class="doc-count">{count} chunks</span></div>', unsafe_allow_html=True)

    with st.expander("Settings"):
        top_k_val = st.slider("Retrieved chunks (Top-K)", 1, max(10, cfg.top_k), cfg.top_k)
        st.caption(f"Embedder: `{cfg.embed_model}`")
        st.caption(f"Storage: `{cfg.chroma_mode}` · {'cloud' if cloud_mode else 'local'}")

# ───────────── Main ─────────────
dot = "ok" if llm_ready else "bad"
st.markdown(
    f'<div class="pills"><span class="pill"><i class="dot {dot}"></i>{"Groq ready" if llm_ready else "No API key"}</span>'
    f'<span class="pill">{html.escape(cfg.llm_model)}</span>'
    f'<span class="pill">{len(st.session_state.indexed_files)} file(s) · {st.session_state.doc_count} chunks</span></div>',
    unsafe_allow_html=True)
if not llm_ready:
    st.error("`GROQ_API_KEY` not found. Add it to `.env` locally or to Streamlit Secrets in the cloud.")

with st.container(key="viewswitch"):
    view = st.segmented_control("View", ["Chat", "Knowledge Map"], default="Chat", key="view",
                                label_visibility="collapsed") or "Chat"

if view == "Chat":
    has_docs = st.session_state.doc_count > 0
    pending = st.session_state.pop("pending_prompt", None)
    if pending:
        st.session_state.messages.append({"role": "user", "content": pending})

    if not st.session_state.messages:
        n_files = len(st.session_state.indexed_files)
        title = "Where should we start?" if has_docs else "Upload a PDF to begin"
        sub = (f"Ask about your {n_files} document(s), or pick a suggestion below." if has_docs
               else "Add a PDF in the sidebar, click Index PDFs, then ask anything about it.")
        st.markdown(f'<div class="hero"><div class="spark">✦</div><div class="hero-title">{title}</div>'
                    f'<div class="hero-sub">{sub}</div></div>', unsafe_allow_html=True)
        typed = st.chat_input("Ask anything about your documents…" if has_docs else "Index a PDF to start chatting",
                              key="chat_input_hero", disabled=not has_docs)
        if has_docs:
            with st.container(key="starters"):
                ca, cb = st.columns(2)
                for i, (icon, label, text) in enumerate(_STARTERS):
                    if (ca if i % 2 == 0 else cb).button(label, icon=icon, key=f"starter_{i}",
                                                         use_container_width=True):
                        st.session_state.pending_prompt = text
                        st.rerun()
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"], avatar=_AV_BOT if msg["role"] == "assistant" else _AV_USER):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    _render_sources(msg.get("sources") or [])
        typed = st.chat_input("Ask a follow-up…", key="chat_input_main", disabled=not has_docs)

    if pending:
        with st.chat_message("assistant", avatar=_AV_BOT):
            if not has_docs:
                answer = "No documents are indexed yet. Upload a PDF and click **Index PDFs**."
                sources: list = []
                st.markdown(answer)
            elif not llm_ready:
                answer, sources = "Cannot answer without `GROQ_API_KEY`.", []
                st.markdown(answer)
            else:
                with st.spinner("Searching your documents…"):
                    index = _get_cached_index(cfg.embed_model, cfg.chroma_mode, cfg.chroma_path, cfg.chroma_collection)
                    stream, sources = (None, [])
                    if index is not None:
                        from retriever import stream_query_with_sources
                        stream, sources = stream_query_with_sources(
                            index, pending, top_k=top_k_val, client=_get_groq_client(api_key), settings=cfg)
                if stream is None:
                    answer = "I couldn't find relevant information for that question."
                    st.markdown(answer)
                else:
                    answer = st.write_stream(stream) or "I couldn't find relevant information for that question."
                    _render_sources(sources)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

    if typed:
        st.session_state.pending_prompt = typed
        st.rerun()

else:
    st.markdown("### 🗺️ 3D Knowledge Map")
    st.caption("Each dot is a document chunk projected into 3D and grouped by file. Click legend entries to filter.")
    if st.button("Generate / refresh map", icon=":material/refresh:", type="primary"):
        with st.spinner("Projecting embeddings into 3D…"):
            from visualizer import build_3d_knowledge_map
            fig, msg = build_3d_knowledge_map(settings=cfg)
            st.session_state.knowledge_map = (fig, msg, st.session_state.doc_count)
    if st.session_state.knowledge_map is not None:
        fig, msg, mapped = st.session_state.knowledge_map
        if fig is not None:
            if mapped != st.session_state.doc_count:
                st.info("The index changed since this map was built. Click refresh to update it.")
            st.plotly_chart(fig, use_container_width=True)
            st.success(msg)
        else:
            st.warning(msg)
    elif st.session_state.doc_count < 4:
        st.info("Index at least 4 chunks to generate a 3D Knowledge Map.")