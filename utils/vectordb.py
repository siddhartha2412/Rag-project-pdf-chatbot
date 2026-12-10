import chromadb

client = chromadb.PersistentClient(
    path=  "database"
)

CONSUMER_PROTECTION_COLLECTION = "consumer_protection_act"

collection = client.get_or_create_collection(
    name=CONSUMER_PROTECTION_COLLECTION
)


def get_collection(name: str = CONSUMER_PROTECTION_COLLECTION):
    return client.get_or_create_collection(name=name)


def store_documents(
    documents: list[dict],
    pdf_name: str,
    collection_name: str = CONSUMER_PROTECTION_COLLECTION,
    batch_size: int = 100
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
        metadatas.append(
            {
                "source": pdf_name,
                "chunk": i
            }
        )

    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        target_collection.upsert(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end]
        )