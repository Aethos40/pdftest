# scripts/test_ingest.py
# Purpose: quick, runnable script to validate ingestion functions.
# Usage:
#   - place a sample PDF at the path defined below or change SAMPLE_PDF to point to your PDF
#   - run: python scripts/test_ingest.py
# The script prints metadata and a short text preview, and performs simple assertions.

import os
from app.ingestion import extract_text_from_pdf, extract_metadata_from_pdf

def run_test(pdf_path: str, preview_chars: int = 800):
    # Ensure the file exists before trying to read it.
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Test PDF not found at: {pdf_path}")

    print(f"Testing PDF: {pdf_path}\n")

    # Extract metadata and print it in a readable form
    meta = extract_metadata_from_pdf(pdf_path)
    print("Metadata:")
    for k, v in meta.items():
        # Print each metadata key and value so you can visually inspect them.
        print(f"  {k}: {v}")

    # Extract the full text and print a preview to inspect extraction quality.
    text = extract_text_from_pdf(pdf_path)
    print("\nText preview (first {n} chars):".format(n=preview_chars))
    print("-" * 80)
    # Show the first `preview_chars` characters so very large PDFs don't flood the console.
    print(text[:preview_chars])
    print("-" * 80)

    # Print a short summary of the extraction result so you can validate programmatically.
    print(f"\nTotal characters extracted: {len(text)}")

    # Basic validations to catch obvious problems:
    # - Ensure the reported page count is positive
    assert meta["num_pages"] > 0, "PDF reports zero pages"
    # - Ensure extracted text is indeed a string
    assert isinstance(text, str), "Extracted text is not a string"

if __name__ == "__main__":
    # Edit this path to a real PDF on your machine for the test run.
    SAMPLE_PDF = r"C:\Users\roryj\OneDrive\01. Masters\MSc-DTS_IO-AQ_Jan2025.pdf"
    run_test(SAMPLE_PDF)