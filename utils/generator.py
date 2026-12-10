from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def rewrite_question(question: str, chat_history: list[dict]) -> str:
    """
    Rewrite a follow-up question into a standalone legal search query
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
Given the following conversation history and a follow-up question, rewrite the follow-up question into a clear, standalone search query for India's Consumer Protection Act, 2019 and related rules.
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
        contents=prompt
    )
    rewritten = (response.text or "").strip()
    return rewritten if rewritten else question


def generate_answer(question: str, context: str):

    prompt = f"""
You are a legal information assistant specializing in India's Consumer Protection Act, 2019 and its associated rules, regulations, and notifications.

Instructions:
1. Answer the user's question using ONLY the provided legal context below.
2. Structure your response clearly:
   - **Direct Answer**: A clear, plain-language answer to the question.
   - **Relevant Provisions**: Cite the specific Section(s), Rule(s), Regulation(s), or Act name mentioned in the text (do not mention PDF filenames).
   - **Key Details / Next Steps** (if applicable from the context): Important conditions, timelines, or remedies stated in the context.
3. Do NOT invent sections, rules, or legal interpretations that are not supported by the context.
4. If the answer is not present in the context, say:
   "I could not find this information in the indexed Consumer Protection Act documents."
5. End every response with a brief disclaimer:
   "*Disclaimer: This information is for educational purposes only and does not constitute formal legal advice. Please consult a qualified legal professional for advice on your specific situation.*"

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text
