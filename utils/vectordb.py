import chromadb

client = chromadb.PersistentClient(path="database")

DEFAULT_COLLECTION = "pdf_documents"

collection = client.get_or_create_collection(name=DEFAULT_COLLECTION)


def get_collection(name: str = DEFAULT_COLLECTION):
    return client.get_or_create_collection(name=name)


def store_documents(
    documents: list[dict],
    pdf_name: str,
    collection_name: str = DEFAULT_COLLECTION,
    batch_size: int = 100,
):
    target_collection = get_collection(collection_name)

    ids = []
    texts = []
    embeddings = []
    metadatas = []

    for i, doc in enumerate(documents):
        ids.append(f"{pdf_name}_chunk_{i}")
        texts.append(doc["text"])
        embeddings.append(doc["embedding"])
        meta = {
            "source": pdf_name,
            "chunk": i,
        }
        if "page" in doc:
            meta["page"] = int(doc["page"])
        metadatas.append(meta)

    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        target_collection.upsert(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )


def list_indexed_pdfs(collection_name: str = DEFAULT_COLLECTION) -> list[str]:
    """Return a sorted list of unique PDF filenames stored in the collection."""
    target_collection = get_collection(collection_name)
    if target_collection.count() == 0:
        return []
    data = target_collection.get(include=["metadatas"])
    sources = {
        meta["source"]
        for meta in data.get("metadatas", [])
        if meta and "source" in meta
    }
    return sorted(sources)


def delete_pdf(pdf_name: str, collection_name: str = DEFAULT_COLLECTION):
    """Delete all chunks belonging to a specific PDF."""
    target_collection = get_collection(collection_name)
    target_collection.delete(where={"source": pdf_name})


def clear_collection(collection_name: str = DEFAULT_COLLECTION):
    """Delete and recreate the collection to remove all indexed PDFs."""
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass
    return client.get_or_create_collection(name=collection_name)
