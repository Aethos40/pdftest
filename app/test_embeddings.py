# app/test_embeddings.py
from embeddings import choose_embeddings, embed_texts_openai, embed_texts_local
import os

sample_texts = [
    "This is a short test sentence.",
    "Another short sentence for embedding."
]

# If using OpenAI, ensure OPENAI_API_KEY env var is set in .env or environment.
print("Attempting OpenAI embeddings (prefer).")
try:
    vecs = choose_embeddings(sample_texts, prefer="openai", batch_size=2)
    print("OpenAI produced", len(vecs), "vectors with dims", len(vecs[0]))
except Exception as e:
    print("OpenAI embedding failed:", e)
    print("Trying local embeddings (if available).")
    try:
        vecs = choose_embeddings(sample_texts, prefer="local")
        print("Local produced", len(vecs), "vectors with dims", len(vecs[0]))
    except Exception as e2:
        print("Local embedding also failed:", e2)