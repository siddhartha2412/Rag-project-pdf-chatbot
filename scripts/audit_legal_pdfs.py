
from pathlib import Path
import pymupdf
import hashlib

PDF_FOLDER = Path("data/raw")


def file_hash(path):
    sha = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha.update(block)

    return sha.hexdigest()


def audit_pdf(path):
    print("\n" + "=" * 70)
    print(f"FILE: {path.name}")

    try:
        with pymupdf.open(path) as doc:
            all_text = []
            weak_pages = []

            for page_number, page in enumerate(doc, start=1):
                text = page.get_text().strip()
                all_text.append(text)

                if len(text) < 50:
                    weak_pages.append(page_number)

            full_text = "\n".join(all_text)

            print(f"Pages: {len(doc)}")
            print(f"Characters: {len(full_text)}")
            print(f"Weak pages (<50 characters): {weak_pages}")

            print("\nTEXT PREVIEW:")
            print(full_text[:700] if full_text else "NO TEXT EXTRACTED")

    except Exception as error:
        print(f"ERROR: {error}")


def main():
    pdf_files = sorted(PDF_FOLDER.glob("*.pdf"))

    print(f"Total PDFs: {len(pdf_files)}")

    hashes = {}

    for pdf in pdf_files:
        digest = file_hash(pdf)
        hashes.setdefault(digest, []).append(pdf.name)

    print("\nEXACT DUPLICATES:")

    duplicates_found = False

    for filenames in hashes.values():
        if len(filenames) > 1:
            duplicates_found = True
            print("\nDuplicate group:")
            for filename in filenames:
                print(f"  - {filename}")

    if not duplicates_found:
        print("No exact duplicates found.")

    print("\n\nDOCUMENT QUALITY AUDIT")

    for pdf in pdf_files:
        audit_pdf(pdf)


if __name__ == "__main__":
    main()
