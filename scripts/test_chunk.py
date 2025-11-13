# scripts/test_chunk.py
# Purpose: validate chunking end-to-end for a sample PDF already tested with ingestion.
# Usage: python scripts/test_chunk.py

import os
from app.ingestion import extract_text_from_pdf, extract_metadata_from_pdf
from app.chunking import chunk_text

def run_chunk_test(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200, preview_n: int = 3):
    # Basic file existence check
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Test PDF not found at: {pdf_path}")

    print(f"Chunk test for: {pdf_path}\n")

    # Reuse your ingestion functions to get full text
    meta = extract_metadata_from_pdf(pdf_path)
    print(f"Document pages: {meta['num_pages']}\n")

    full_text = extract_text_from_pdf(pdf_path)
    if not full_text:
        print("Warning: extracted text is empty. If the PDF is a scanned image you need OCR before chunking.")
        return

    # Create chunks
    chunks = chunk_text(full_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Total chunks created: {len(chunks)}\n")

    # Print a small sample of chunks for manual quality inspection
    for i, c in enumerate(chunks[:preview_n]):
        print(f"--- chunk {i} (length {len(c)} chars) ---")
        print(c[:800])  # print up to 800 chars of the chunk for preview
        print("\n")

    # Programmatic checks:
    assert len(chunks) > 0, "No chunks produced"
    # Each chunk should be <= chunk_size + small allowance (implementation detail)
    max_len = max(len(c) for c in chunks)
    assert max_len <= chunk_size + 50, f"Chunk longer than expected: {max_len} > {chunk_size}"

    print("Chunking assertions passed.")

if __name__ == "__main__":
    # Put your real path here (use the same SAMPLE_PDF you tested earlier)
    SAMPLE_PDF = r"C:\Users\roryj\OneDrive\01. Masters\MSc-DTS_IO-AQ_Jan2025.pdf"
    run_chunk_test(SAMPLE_PDF)