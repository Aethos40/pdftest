# app/ingestion.py
"""
Ingestion helpers for PDF documents using pypdf.

Key responsibilities:
- Extract per-page text from PDFs (robust to pages that fail to extract).
- Gather both PDF metadata (title/author/etc.) and OS-level file metadata.
- Build a deterministic doc_id to avoid accidental duplicate ingestion.
- Provide an option to persist page-level records as newline-delimited JSON (ndjson).
- Provide a convenience to concatenate page texts into a single document string.
"""

import os
import json
import datetime
from pathlib import Path
from typing import List, Dict, Any
from hashlib import sha1
from pypdf import PdfReader


def extract_pages_text(path: str) -> List[Dict[str, Any]]:
    """
    Read a PDF and return a list of page records:
      [{ "page_number": int, "text": str }, ... ]

    Why per-page?
    - Keeps provenance (so UI can show page numbers for search hits).
    - Avoids losing structure when one page fails extraction.
    """
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            # pypdf's page.extract_text() returns None if no text could be found
            text = page.extract_text() or ""
        except Exception:
            # If extraction fails for a page, record an empty string and continue.
            text = ""
        pages.append({"page_number": i + 1, "text": text})
    return pages


def extract_pdf_metadata(path: str) -> Dict[str, Any]:
    """
    Extract basic PDF metadata and OS-level file metadata.

    Returned keys:
      - title, author, producer, num_pages (from PDF metadata where available)
      - filename, filepath, filesize, created, modified (from OS)
    """
    reader = PdfReader(path)
    # pypdf stores metadata in reader.metadata; safeguard against None
    meta = reader.metadata or {}

    # Try attribute access first (some pypdf versions expose attributes), then dict keys
    title = getattr(meta, "title", "") or meta.get("/Title", "") or ""
    author = getattr(meta, "author", "") or meta.get("/Author", "") or ""
    producer = getattr(meta, "producer", "") or meta.get("/Producer", "") or ""
    num_pages = len(reader.pages)

    # OS-level metadata is useful for UI filters and deduplication
    st = os.stat(path)
    return {
        "title": title,
        "author": author,
        "producer": producer,
        "num_pages": num_pages,
        "filename": Path(path).name,
        "filepath": str(Path(path).resolve()),
        "filesize": st.st_size,
        "created": datetime.datetime.fromtimestamp(st.st_ctime).isoformat(),
        "modified": datetime.datetime.fromtimestamp(st.st_mtime).isoformat()
    }


def build_doc_id(path: str) -> str:
    """
    Deterministic doc_id for each file.

    Uses sha1 hash of (absolute filepath | modified time | size).
    This reduces accidental duplicates when filename alone isn't unique.
    """
    p = Path(path).resolve().as_posix()
    st = os.stat(path)
    key = f"{p}|{st.st_mtime}|{st.st_size}"
    return sha1(key.encode("utf-8")).hexdigest()


def ingest_files(paths: List[str], output_ndjson: str = None) -> List[Dict[str, Any]]:
    """
    Ingest a list of PDF file paths into page-level records.

    Returns:
      - List of dicts, each with:
        doc_id, filename, filepath, filesize, created, modified, page_number, text

    If output_ndjson is provided, persist records as newline-delimited JSON
    for easy inspection and reproducibility.
    """
    results: List[Dict[str, Any]] = []
    for path in paths:
        # Collect metadata and deterministic doc id
        meta = extract_pdf_metadata(path)
        doc_id = build_doc_id(path)

        # Extract each page's text; page order is preserved
        pages = extract_pages_text(path)
        for p in pages:
            rec = {
                "doc_id": doc_id,
                "filename": meta["filename"],
                "filepath": meta["filepath"],
                "filesize": meta["filesize"],
                "created": meta["created"],
                "modified": meta["modified"],
                "page_number": p["page_number"],
                "text": p["text"]
            }
            results.append(rec)

    # Optional checkpoint: write ndjson so we don't need to reparse PDFs during development
    if output_ndjson:
        with open(output_ndjson, "w", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return results


def concat_document_text(records: List[Dict[str, Any]]) -> str:
    """
    Convenience function: join page texts in page order into a single document string.

    Useful when a downstream component expects a single text blob (your earlier API).
    """
    ordered = sorted(records, key=lambda r: r["page_number"])
    return "\n".join(r.get("text", "") for r in ordered)


if __name__ == "__main__":
    # Simple CLI for quick local testing:
    # python app/ingestion.py path/to/a.pdf path/to/b.pdf --out ingested.ndjson
    import argparse
    parser = argparse.ArgumentParser(description="Ingest PDFs into page-level records.")
    parser.add_argument("paths", nargs="+", help="Paths to PDF files to ingest.")
    parser.add_argument("--out", default=None, help="Optional ndjson output file path.")
    args = parser.parse_args()

    recs = ingest_files(args.paths, output_ndjson=args.out)
    print(f"Ingested {len(recs)} page records.")