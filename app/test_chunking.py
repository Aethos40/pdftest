# app/test_chunking.py
from chunking import chunk_text, chunk_records
import json

sample = (
    "This is sentence one. This is sentence two. " * 30 +
    "\n\nA new paragraph starts here and continues with more text. " * 20
)

print("Sample length (chars):", len(sample))
chunks = chunk_text(sample, max_tokens=150, overlap_tokens=30)
print("Chunks produced:", len(chunks))
for i, c in enumerate(chunks[:3]):
    print(f"--- chunk {i+1} tokens:", len(__import__("tiktoken").get_encoding("cl100k_base").encode(c)))
    print(c[:200].replace("\n", " "), "\n")
    