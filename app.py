import streamlit as st

from utils.retriever import retrieve
from utils.generator import generate_answer, rewrite_question
from utils.vectordb import CONSUMER_PROTECTION_COLLECTION, get_collection


st.set_page_config(
    page_title="Consumer Protection Act Assistant",
    page_icon="⚖️"
)

st.title("⚖️ Consumer Protection Act Assistant")
st.caption(
    "Ask questions about India's Consumer Protection Act, 2019, "
    "E-Commerce Rules, Dark Patterns Guidelines, CCPA Regulations, and CDRC Rules."
)


# -------------------------
# Sidebar Controls
# -------------------------

collection = get_collection(CONSUMER_PROTECTION_COLLECTION)
chunk_count = collection.count()

with st.sidebar:
    st.header("Assistant Controls")
    st.metric("Indexed Legal Chunks", chunk_count)

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "Powered by India's Consumer Protection Act, 2019 and associated "
        "rules, regulations, and guidelines."
    )


if chunk_count == 0:
    st.warning(
        "The Consumer Protection Act knowledge base is empty. "
        "Run `python scripts/ingest_consumer_act.py` to index the legal PDFs in `data/Raw/`."
    )


# -------------------------
# Chat History
# -------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# -------------------------
# Sample Quick-Ask Buttons
# -------------------------

SAMPLE_QUESTIONS = [
    "What are the rights of a consumer under the Consumer Protection Act, 2019?",
    "What is the pecuniary jurisdiction of the District, State, and National Commissions?",
    "What are dark patterns under the 2023 Guidelines?",
    "What is the time limit for filing a consumer complaint?",
]

pending_question = None

if not st.session_state.messages:
    st.markdown("**Try asking:**")
    cols = st.columns(2)
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        if cols[idx % 2].button(sample, use_container_width=True, key=f"sample_{idx}"):
            pending_question = sample


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("excerpts"):
            with st.expander("📄 View Retrieved Legal Excerpts"):
                for i, excerpt in enumerate(message["excerpts"], start=1):
                    st.markdown(f"**Excerpt {i}**")
                    st.caption(" ".join(excerpt.split()))
                    if i < len(message["excerpts"]):
                        st.divider()


# -------------------------
# Chat Input
# -------------------------

user_input = st.chat_input(
    "Ask a question about the Consumer Protection Act, 2019..."
)
question = pending_question or user_input


if question:
    with st.chat_message("user"):
        st.markdown(question)

    history_before = list(st.session_state.messages)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    excerpts = []

    if chunk_count == 0:
        answer = (
            "The Consumer Protection Act knowledge base has not been indexed yet. "
            "Please run `python scripts/ingest_consumer_act.py` first."
        )
    else:
        with st.spinner("Searching Consumer Protection Act documents..."):
            search_query = rewrite_question(question, history_before)
            results = retrieve(search_query, top_k=10)
            excerpts = results.get("documents", [[]])[0]
            context = "\n\n---\n\n".join(excerpts)
            answer = generate_answer(question, context)

    with st.chat_message("assistant"):
        st.markdown(answer)
        if excerpts:
            with st.expander("📄 View Retrieved Legal Excerpts"):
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

    if pending_question:
        st.rerun()

