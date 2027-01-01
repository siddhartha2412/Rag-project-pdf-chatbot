# 📚 PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **ChromaDB**, **Sentence Transformers**, and **Google Gemini** that lets you upload any PDF and ask questions about its contents.

## ✨ Features

- **Simple PDF Upload**: Upload any PDF directly from the UI—no pre-bundled documents required.
- **Hybrid Retrieval (Semantic + BM25)**: Combines dense vector search (ChromaDB + Sentence Transformers) with BM25 keyword ranking via Reciprocal Rank Fusion (RRF) for more accurate chunk retrieval.
- **Conversational Follow-Ups**: Automatically rewrites follow-up questions using chat history into standalone search queries.
- **Grounded Answers with Sources**: Uses Google Gemini (`gemini-2.5-flash`) to answer strictly from the uploaded PDF and lets you inspect the retrieved excerpts.

## 🛠️ Tech Stack

- **UI**: Streamlit
- **LLM**: Google Gemini (`google-genai`)
- **Vector Store**: ChromaDB (persistent local storage)
- **Embeddings**: Sentence Transformers
- **Text Splitting**: LangChain Text Splitters
- **PDF Parsing**: PyPDF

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

Create a `.env` file in the project root and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Run the app

```bash
streamlit run app.py
```

Open the local URL shown in your terminal (usually `http://localhost:8501`), upload a PDF, and start asking questions.
