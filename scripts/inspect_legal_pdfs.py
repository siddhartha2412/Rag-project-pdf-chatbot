

from pathlib import Path
import pymupdf

PDF_FOLDER = Path("data/raw")

def inspect_pdf(pdf_path):
    try:
        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)
            page_text_lengths = [
                len(page.get_text().strip())
                for page in doc
            ]

            total_chars = sum(page_text_lengths)
            empty_pages = sum(length == 0 for length in page_text_lengths)

            return {
                "filename": pdf_path.name,
                "pages": total_pages,
                "characters": total_chars,
                "empty_pages": empty_pages,
                "status": "OK" if total_chars > 0 else "OCR NEEDED"
            }

    except Exception as error:
        return {
            "filename": pdf_path.name,
            "status": f"ERROR: {error}"
        }


def main():
    pdf_files = sorted(PDF_FOLDER.glob("*.pdf"))

    print(f"\nTotal PDFs found: {len(pdf_files)}\n")

    for pdf in pdf_files:
        result = inspect_pdf(pdf)

        print("-" * 60)
        for key, value in result.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
