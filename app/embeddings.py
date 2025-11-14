# app/embeddings.py
"""
Local-only embeddings using sentence-transformers.

- Uses a single model: sentence-transformers/all-mpnet-base-v2
- Provides:
    - embed_texts(texts) -> List[List[float]]
    - embed_query(text)  -> List[float]
    - choose_embeddings(...) for backward compatibility (always local)
    - embed_texts_local(...) used by older code/tests
"""

from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """
    Lazily load and cache the SentenceTransformer model.
    """
    return SentenceTransformer(EMBED_MODEL_NAME)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of texts into a list of vectors (Python lists).

    - Normalizes embeddings so cosine similarity behaves nicely.
    """
    if not texts:
        return []

    model = _get_model()
    embs = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    if isinstance(embs, np.ndarray):
        return embs.tolist()
    else:
        # Just in case sentence_transformers returns a list-like
        return [list(e) for e in embs]


def embed_query(text: str) -> List[float]:
    """
    Convenience wrapper to embed a single query string.
    """
    return embed_texts([text])[0]


# ---- Backwards-compatibility helpers (used by tests / older code) ----

def embed_texts_local(texts: List[str], **_: object) -> List[List[float]]:
    """
    Local embedding helper kept for compatibility with existing tests.
    Ignores any extra keyword arguments.
    """
    return embed_texts(texts)


def embed_texts_openai(texts: List[str], **_: object) -> List[List[float]]:
    """
    Placeholder for OpenAI embeddings.

    We keep the function so existing imports don't break, but we now only
    support local embeddings. If you want OpenAI embeddings later, you can
    implement them here.
    """
    raise RuntimeError(
        "OpenAI embeddings are not configured. "
        "The project now uses local embeddings only."
    )


def choose_embeddings(
    texts: List[str],
    prefer: str = "local",
    **kwargs: object,
) -> List[List[float]]:
    """
    Backwards-compatible wrapper. Previously this could route to OpenAI
    or local – now it always uses local embeddings.
    """
    return embed_texts_local(texts, **kwargs)
