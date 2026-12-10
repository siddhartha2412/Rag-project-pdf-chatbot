import re
from langchain_text_splitters import RecursiveCharacterTextSplitter


GAZETTE_NOISE_PATTERNS = [
    r"(?im)^.*THE GAZETTE OF INDIA\s*:\s*EXTRAORDINARY.*$",
    r"(?im)^.*\[PART\s+[IVX]+[^\]]*\].*$",
    r"(?im)^.*भारत का राजपत्र.*$",
    r"(?im)^\s*\d{1,3}\s*$",
]


def clean_legal_text(text: str) -> str:
    """
    Remove recurring Indian Gazette headers, footers, and excess blank lines.
    """
    cleaned = text
    for pattern in GAZETTE_NOISE_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned)

    # Collapse 3+ newlines into 2 and strip trailing spaces per line
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def chunk_text(text: str) -> list[str]:
    """
    Split legal text into clean chunks aligned with Chapter, Section,
    Rule, sub-section, and sentence boundaries.
    """
    cleaned = clean_legal_text(text)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1400,
        chunk_overlap=150,
        is_separator_regex=True,
        separators=[
            r"\n(?=CHAPTER\s+[IVXLC]+)",
            r"\n(?=\d+\.\s+(?:\(\d+\)|[A-Z]))",
            r"\n(?=\(\d+\)\s+)",
            r"\n\n",
            r"(?<=\.)\s+",
            r"\n",
            r"\s+",
            "",
        ],
    )

    raw_chunks = splitter.split_text(cleaned)
    return [c.strip() for c in raw_chunks if len(c.strip()) >= 40]


