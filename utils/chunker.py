import re
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """
    Normalize whitespace and collapse excessive blank lines.
    """
    cleaned = re.sub(r"[ \t]+\n", "\n", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    """
    Split PDF text into overlapping chunks along natural boundaries.
    """
    cleaned = clean_text(text)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    raw_chunks = splitter.split_text(cleaned)
    return [c.strip() for c in raw_chunks if len(c.strip()) >= 20]


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict]:
    """
    Split page-level PDF text into overlapping chunks while preserving page numbers.
    Returns [{"text": "...", "page": 1}, ...].
    """
    chunks = []
    for page_info in pages:
        page_num = page_info["page"]
        for chunk in chunk_text(
            page_info["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ):
            chunks.append({"text": chunk, "page": page_num})
    return chunks
