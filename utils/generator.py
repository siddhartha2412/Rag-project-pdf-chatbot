import os
from collections.abc import Iterator
from dotenv import load_dotenv
from google import genai

load_dotenv()

_client: genai.Client | None = None


def _get_api_key() -> str | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key
    try:
        import streamlit as st
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = _get_api_key()
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Set it in your .env file or Streamlit secrets."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def rewrite_question(question: str, chat_history: list[dict]) -> str:
    """
    Rewrite a follow-up question into a standalone search query
    using the last few turns of conversation history.
    """
    if not chat_history:
        return question

    recent_turns = chat_history[-6:]
    history_text = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content'][:400]}"
        for msg in recent_turns
    )

    prompt = f"""
Given the following conversation history and a follow-up question, rewrite the follow-up question into a clear, standalone search query.
If the question is already standalone, return it unchanged.
Return ONLY the rewritten question, with no extra text.

Conversation History:
{history_text}

Follow-up Question:
{question}

Standalone Query:
"""

    response = _get_client().models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    rewritten = (response.text or "").strip()
    return rewritten if rewritten else question


def _build_answer_prompt(question: str, context: str) -> str:
    return f"""
You are a helpful AI assistant that answers questions based strictly on the provided PDF document context.

Instructions:
1. Answer the user's question clearly and concisely using ONLY the provided context below.
2. When referencing information, cite the page number (and document name if multiple documents are present) in parentheses, e.g., (Page 3).
3. Do NOT invent information that is not supported by the context.
4. If the answer is not present in the context, say:
   "I could not find this information in the uploaded PDF(s)."

Context:
{context}

Question:
{question}

Answer:
"""


def generate_answer(question: str, context: str) -> str:
    response = _get_client().models.generate_content(
        model="gemini-2.5-flash",
        contents=_build_answer_prompt(question, context),
    )
    return response.text or ""


def stream_answer(question: str, context: str) -> Iterator[str]:
    """Stream the generated answer token-by-token."""
    response_stream = _get_client().models.generate_content_stream(
        model="gemini-2.5-flash",
        contents=_build_answer_prompt(question, context),
    )
    for chunk in response_stream:
        if chunk.text:
            yield chunk.text
