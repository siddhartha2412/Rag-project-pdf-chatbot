# 📚 PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **ChromaDB**, **Sentence Transformers**, and **Google Gemini** that lets you upload one or more PDFs and ask questions with page-cited, streamed answers.

## ✨ Features

- **Multi-PDF Upload & Search Scope**: Upload multiple PDFs directly from the UI and choose to query across all uploaded PDFs or a single document.
- **Hybrid Retrieval (Semantic + BM25)**: Combines dense vector search (ChromaDB + Sentence Transformers) with BM25 keyword ranking via Reciprocal Rank Fusion (RRF) for accurate chunk retrieval.
- **Page-Number Citations & Source Excerpts**: Tracks PDF page numbers during chunking so answers cite exact pages and you can inspect every retrieved excerpt.
- **Streaming Responses**: Streams Google Gemini (`gemini-2.5-flash`) responses live token-by-token.
- **Conversational Follow-Ups**: Automatically rewrites follow-up questions using chat history into standalone search queries.

## 🛠️ Tech Stack

- **UI**: Streamlit
- **LLM**: Google Gemini (`google-genai`)
- **Vector Store**: ChromaDB (persistent local storage)
- **Embeddings**: Sentence Transformers (`all-MiniLM-L6-v2`)
- **Text Splitting**: LangChain Text Splitters
- **PDF Parsing**: PyMuPDF (`pymupdf`)

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/siddhartha2412/Rag-project-pdf-chatbot.git
cd Rag-project-pdf-chatbot
```

### 2. Install dependencies

Using `uv`:
```bash
uv sync
```

Or using `pip`:
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

*(On Streamlit Community Cloud, add `GEMINI_API_KEY` in **App Settings → Secrets**—the app reads from `st.secrets` automatically.)*

### 4. Run the app

```bash
streamlit run app.py
```

Open the local URL shown in your terminal (usually `http://localhost:8501`), upload your PDF(s), and start asking questions.
