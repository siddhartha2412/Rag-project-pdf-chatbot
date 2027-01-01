from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(chunks: list[str] | list[dict]) -> list[dict]:
    """
    Generate embeddings for document chunks (accepts list of strings or
    list of dicts with 'text' and optional 'page').
    """
    if not chunks:
        return []

    texts = [c["text"] if isinstance(c, dict) else c for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True)

    documents = []
    for chunk, text, embedding in zip(chunks, texts, embeddings):
        doc = {
            "text": text,
            "embedding": embedding.tolist(),
        }
        if isinstance(chunk, dict) and "page" in chunk:
            doc["page"] = chunk["page"]
        documents.append(doc)

    return documents


def embed_query(question: str):
    """
    Generate embedding for a user question.
    """
    embedding = model.encode(question, convert_to_numpy=True)
    return embedding.tolist()
