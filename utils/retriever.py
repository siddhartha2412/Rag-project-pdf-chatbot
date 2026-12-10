import math
import re
from collections import Counter

from utils.embedder import embed_query
from utils.vectordb import CONSUMER_PROTECTION_COLLECTION, get_collection

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "to", "under", "what", "when", "where", "which", "who", "why", "with",
    # Domain boilerplate that appears in almost every Gazette notification header
    "act", "2019", "consumer", "protection", "india", "gazette", "ministry",
    "notification", "rules", "regulations", "extraordinary", "delhi",
}

_corpus_cache: dict[str, dict] = {}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _get_corpus(collection_name: str) -> dict:
    target_collection = get_collection(collection_name)
    count = target_collection.count()

    cached = _corpus_cache.get(collection_name)
    if cached and cached["count"] == count:
        return cached

    data = target_collection.get(include=["documents", "metadatas"])
    ids = data.get("ids", [])
    docs = data.get("documents", [])
    metas = data.get("metadatas", [])

    tokenized_docs = [_tokenize(doc) for doc in docs]
    doc_freq = Counter()
    for tokens in tokenized_docs:
        for token in set(tokens):
            doc_freq[token] += 1

    avg_len = (
        sum(len(t) for t in tokenized_docs) / len(tokenized_docs)
        if tokenized_docs else 1.0
    )

    corpus = {
        "count": count,
        "ids": ids,
        "documents": docs,
        "metadatas": metas,
        "tokenized_docs": tokenized_docs,
        "doc_freq": doc_freq,
        "avg_len": avg_len,
    }
    _corpus_cache[collection_name] = corpus
    return corpus


def _bm25_rank(
    question: str,
    corpus: dict,
    pdf_name: str | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[str]:
    query_tokens = _tokenize(question)
    if not query_tokens or corpus["count"] == 0:
        return []

    n_docs = corpus["count"]
    avg_len = corpus["avg_len"]
    doc_freq = corpus["doc_freq"]

    scored = []
    for doc_id, tokens, meta in zip(
        corpus["ids"], corpus["tokenized_docs"], corpus["metadatas"]
    ):
        if pdf_name and (not meta or meta.get("source") != pdf_name):
            continue

        tf = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0

        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freq.get(term, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = freq + k1 * (1 - b + b * (doc_len / avg_len))
            score += idf * (freq * (k1 + 1)) / denom

        if score > 0:
            scored.append((score, doc_id))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc_id for _, doc_id in scored]


def retrieve(
    question: str,
    top_k: int = 10,
    pdf_name: str | None = None,
    collection_name: str = CONSUMER_PROTECTION_COLLECTION,
):
    target_collection = get_collection(collection_name)
    total_count = target_collection.count()
    if total_count == 0:
        return {"documents": [[]], "metadatas": [[]]}

    # 1. Semantic search
    semantic_k = min(max(top_k * 3, 25), total_count)
    query_embedding = embed_query(question)
    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": semantic_k,
    }
    if pdf_name:
        query_kwargs["where"] = {"source": pdf_name}

    semantic_results = target_collection.query(**query_kwargs)
    semantic_ids = semantic_results.get("ids", [[]])[0]

    # 2. Keyword (BM25) search
    corpus = _get_corpus(collection_name)
    keyword_ids = _bm25_rank(question, corpus, pdf_name=pdf_name)[:semantic_k]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores: dict[str, float] = {}
    rrf_k = 60

    for rank, doc_id in enumerate(semantic_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, doc_id in enumerate(keyword_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    top_ids = sorted(rrf_scores, key=lambda d: rrf_scores[d], reverse=True)[:top_k]

    id_to_idx = {doc_id: idx for idx, doc_id in enumerate(corpus["ids"])}
    documents = [corpus["documents"][id_to_idx[d]] for d in top_ids if d in id_to_idx]
    metadatas = [corpus["metadatas"][id_to_idx[d]] for d in top_ids if d in id_to_idx]

    return {
        "documents": [documents],
        "metadatas": [metadatas],
    }

