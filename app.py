from pathlib import Path
import tempfile
import streamlit as st

from utils.loader import load_pdf_pages
from utils.chunker import chunk_pages
from utils.embedder import embed_text
from utils.vectordb import (
    store_documents,
    list_indexed_pdfs,
    clear_collection,
)
from utils.retriever import retrieve
from utils.generator import stream_answer, rewrite_question


st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
)

st.title("📚 PDF RAG Chatbot")
st.caption("Upload one or more PDFs and ask questions with page-cited answers.")


# -------------------------
# Session State
# -------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_pdfs" not in st.session_state:
    st.session_state.processed_pdfs = set(list_indexed_pdfs())


# -------------------------
# PDF Upload
# -------------------------

uploaded_files = st.file_uploader(
    "Upload PDF(s)",
    type=["pdf"],
    accept_multiple_files=True,
    key="pdf_uploader",
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        pdf_name = Path(uploaded_file.name).name
        if pdf_name not in st.session_state.processed_pdfs:
            with st.spinner(f"Processing {pdf_name}..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = Path(tmp.name)

                try:
                    pages = load_pdf_pages(tmp_path)
                    chunks = chunk_pages(pages)
                    documents = embed_text(chunks)
                    store_documents(documents, pdf_name)
                finally:
                    tmp_path.unlink(missing_ok=True)

            st.session_state.processed_pdfs.add(pdf_name)
            st.success(
                f"✅ {pdf_name} indexed ({len(pages)} pages, {len(chunks)} chunks)."
            )


# -------------------------
# Sidebar Controls
# -------------------------

indexed_pdfs = list_indexed_pdfs()

with st.sidebar:
    st.header("Documents & Controls")

    if indexed_pdfs:
        scope_options = ["All uploaded PDFs"] + indexed_pdfs
        selected_scope = st.selectbox("Search scope", scope_options)
        selected_pdf = None if selected_scope == "All uploaded PDFs" else selected_scope
    else:
        selected_pdf = None
        st.info("No PDFs indexed yet. Upload a PDF to get started.")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if indexed_pdfs and st.button("🧹 Clear Indexed PDFs", use_container_width=True):
        clear_collection()
        st.session_state.processed_pdfs = set()
        st.session_state.messages = []
        st.rerun()


def _render_excerpts(excerpts: list[str], metadatas: list[dict]):
    if not excerpts:
        return
    with st.expander("📄 View Retrieved Excerpts"):
        for i, (excerpt, meta) in enumerate(zip(excerpts, metadatas), start=1):
            source = meta.get("source", "PDF") if meta else "PDF"
            page = meta.get("page") if meta else None
            label = f"**Excerpt {i} — {source}" + (f" (Page {page})**" if page else "**")
            st.markdown(label)
            st.caption(" ".join(excerpt.split()))
            if i < len(excerpts):
                st.divider()


# -------------------------
# Chat History
# -------------------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("excerpts"):
            _render_excerpts(message["excerpts"], message.get("metadatas", []))


# -------------------------
# Chat Input
# -------------------------

question = st.chat_input("Ask something about your PDF(s)...")

if question:
    if not indexed_pdfs:
        st.warning("Please upload at least one PDF before asking a question.")
    else:
        with st.chat_message("user"):
            st.markdown(question)

        history_before = list(st.session_state.messages)
        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.spinner("Searching PDF(s)..."):
            search_query = rewrite_question(question, history_before)
            results = retrieve(
                search_query,
                pdf_name=selected_pdf,
                top_k=5,
            )
            excerpts = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]

            context_blocks = []
            for excerpt, meta in zip(excerpts, metadatas):
                source = meta.get("source", "PDF") if meta else "PDF"
                page = meta.get("page") if meta else None
                header = f"[Source: {source}, Page {page}]" if page else f"[Source: {source}]"
                context_blocks.append(f"{header}\n{excerpt}")
            context = "\n\n---\n\n".join(context_blocks)

        with st.chat_message("assistant"):
            answer = st.write_stream(stream_answer(question, context))
            _render_excerpts(excerpts, metadatas)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "excerpts": excerpts,
            "metadatas": metadatas,
        })
