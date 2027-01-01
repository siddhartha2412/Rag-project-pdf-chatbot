from pathlib import Path
import pymupdf


def load_pdf_pages(pdf_path) -> list[dict]:
    """
    Read every page from a PDF and return a list of dicts:
    [{"page": 1, "text": "..."}, ...]
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"{pdf_path} not found.")

    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text().strip()
            if page_text:
                pages.append({"page": page_num, "text": page_text})
    return pages


def load_pdf(pdf_path) -> str:
    """
    Read every page from a PDF and return the full extracted text.
    """
    pages = load_pdf_pages(pdf_path)
    return "\n\n".join(p["text"] for p in pages)
