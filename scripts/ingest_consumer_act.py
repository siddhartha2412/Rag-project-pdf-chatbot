import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.loader import load_pdf
from utils.chunker import chunk_text
from utils.embedder import embed_text
from utils.vectordb import (
    CONSUMER_PROTECTION_COLLECTION,
    client,
    get_collection,
    store_documents,
)

PDF_FOLDER = PROJECT_ROOT / "data" / "Raw"

# Administrative / internal staff PDFs that dilute consumer-law retrieval
EXCLUDED_FILENAME_KEYWORDS = (
    "ncdrc(group",
    "ncdrc(registrar",
    "recruitment rules",
    "annual report rules",
    "annual statement",
    "qualification for appointment",
    "engagement of expert",
)


def is_excluded(filename: str) -> bool:
    lower = filename.lower()
    return any(keyword in lower for keyword in EXCLUDED_FILENAME_KEYWORDS)


def file_hash(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    if not PDF_FOLDER.exists():
        raise FileNotFoundError(f"PDF folder not found: {PDF_FOLDER}")

    # Rebuild collection cleanly so removed/re-chunked PDFs do not leave stale chunks
    try:
        client.delete_collection(name=CONSUMER_PROTECTION_COLLECTION)
        print(f"Cleared existing collection: {CONSUMER_PROTECTION_COLLECTION}")
    except Exception:
        pass

    pdf_files = sorted(PDF_FOLDER.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files in {PDF_FOLDER}")

    seen_hashes: dict[str, str] = {}
    indexed_files = 0
    skipped_excluded = 0
    skipped_duplicates = 0
    skipped_empty = 0
    total_chunks = 0

    for pdf_path in pdf_files:
        if is_excluded(pdf_path.name):
            print(f"[SKIP ADMIN/STAFF] {pdf_path.name}")
            skipped_excluded += 1
            continue

        digest = file_hash(pdf_path)
        if digest in seen_hashes:
            print(f"[SKIP DUPLICATE] {pdf_path.name} (same as {seen_hashes[digest]})")
            skipped_duplicates += 1
            continue
        seen_hashes[digest] = pdf_path.name

        try:
            text = load_pdf(pdf_path).strip()
        except Exception as exc:
            print(f"[ERROR] Failed to read {pdf_path.name}: {exc}")
            skipped_empty += 1
            continue

        if len(text) < 50:
            print(f"[SKIP EMPTY/SCANNED] {pdf_path.name} ({len(text)} chars)")
            skipped_empty += 1
            continue

        chunks = chunk_text(text)
        if not chunks:
            print(f"[SKIP NO CHUNKS] {pdf_path.name}")
            skipped_empty += 1
            continue

        documents = embed_text(chunks)
        store_documents(
            documents=documents,
            pdf_name=pdf_path.name,
            collection_name=CONSUMER_PROTECTION_COLLECTION,
        )

        indexed_files += 1
        total_chunks += len(chunks)
        print(f"[INDEXED] {pdf_path.name} -> {len(chunks)} chunks")

    collection = get_collection(CONSUMER_PROTECTION_COLLECTION)
    print("\n" + "=" * 60)
    print(f"Collection: {CONSUMER_PROTECTION_COLLECTION}")
    print(f"Indexed PDFs: {indexed_files}")
    print(f"Skipped admin/staff PDFs: {skipped_excluded}")
    print(f"Skipped duplicates: {skipped_duplicates}")
    print(f"Skipped empty/unreadable: {skipped_empty}")
    print(f"Chunks processed this run: {total_chunks}")
    print(f"Total chunks in collection: {collection.count()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
