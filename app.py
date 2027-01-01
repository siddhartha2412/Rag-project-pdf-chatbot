from pathlib import Path
import streamlit as st

from utils.loader import load_pdf
from utils.chunker import chunk_text
from utils.embedder import embed_text
from utils.vectordb import store_documents
from utils.retriever import retrieve
from utils.generator import generate_answer, rewrite_question


st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
)

st.title("📚 PDF RAG Chatbot")
st.caption("Upload a PDF and ask questions about its contents.")


# -------------------------
# Sidebar Controls
# -------------------------

with st.sidebar:
    st.header("Controls")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# -------------------------
# PDF Upload
# -------------------------

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"],
    key="pdf_uploader",
)

if uploaded_file is not None:
    if (
        "processed_pdf" not in st.session_state
        or st.session_state.processed_pdf != uploaded_file.name
    ):
        temp_path = "uploaded.pdf"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Extracting text and creating embeddings..."):
            text = load_pdf(temp_path)
            chunks = chunk_text(text)
            documents = embed_text(chunks)
            pdf_name = Path(uploaded_file.name).name
            store_documents(documents, pdf_name)

        st.session_state.processed_pdf = uploaded_file.name
        st.session_state.pdf_name = pdf_name
        st.session_state.messages = []

        st.success(
            f"✅ {pdf_name} processed successfully! {len(chunks)} chunks stored."
        )


# -------------------------
# Chat History
# -------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("excerpts"):
            with st.expander("📄 View Retrieved Excerpts"):
                for i, excerpt in enumerate(message["excerpts"], start=1):
                    st.markdown(f"**Excerpt {i}**")
                    st.caption(" ".join(excerpt.split()))
                    if i < len(message["excerpts"]):
                        st.divider()


# -------------------------
# Chat Input
# -------------------------

question = st.chat_input("Ask something about the PDF...")

if question:
    if "pdf_name" not in st.session_state:
        st.warning("Please upload a PDF first before asking a question.")
    else:
        with st.chat_message("user"):
            st.markdown(question)

        history_before = list(st.session_state.messages)
        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.spinner("Searching PDF and generating answer..."):
            search_query = rewrite_question(question, history_before)
            results = retrieve(
                search_query,
                pdf_name=st.session_state.pdf_name,
                top_k=5,
            )
            excerpts = results.get("documents", [[]])[0]
            context = "\n\n---\n\n".join(excerpts)
            answer = generate_answer(question, context)

        with st.chat_message("assistant"):
            st.markdown(answer)
            if excerpts:
                with st.expander("📄 View Retrieved Excerpts"):
                    for i, excerpt in enumerate(excerpts, start=1):
                        st.markdown(f"**Excerpt {i}**")
                        st.caption(" ".join(excerpt.split()))
                        if i < len(excerpts):
                            st.divider()

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "excerpts": excerpts,
        })
