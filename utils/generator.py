from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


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

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    rewritten = (response.text or "").strip()
    return rewritten if rewritten else question


def generate_answer(question: str, context: str) -> str:
    prompt = f"""
You are a helpful AI assistant that answers questions based strictly on the provided PDF document context.

Instructions:
1. Answer the user's question clearly and concisely using ONLY the provided context below.
2. Do NOT invent information that is not supported by the context.
3. If the answer is not present in the context, say:
   "I could not find this information in the uploaded PDF."

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    return response.text
