# app/embeddings.py
"""
Local embeddings helper using sentence-transformers.

Notes:
- This module loads a SentenceTransformer model and exposes choose_embeddings(...)
  which returns plain Python lists (List[List[float]]) compatible with the rest
  of the pipeline.
- It caches loaded models in a thread-safe in-memory cache so repeated calls
  reuse the same model instance (important for Streamlit to avoid reloads).
- Device handling:
  - If device is None the code auto-detects CUDA via torch.cuda.is_available().
  - Accepted device strings: "cuda" or "cpu".
  - When running on GPU, ensure you installed a matching torch wheel for your CUDA version.
- Model name suggestions:
  - "sentence-transformers/all-mpnet-base-v2"  (high quality, medium size)
  - "sentence-transformers/all-distilroberta-v1" (smaller, faster)
  - "sentence-transformers/paraphrase-multilingual-mpnet-base-v2" (multilingual)
- Performance tips:
  - Increase batch_size on GPU for throughput (e.g., 64 or 128).
  - Lower batch_size on CPU (e.g., 8–32) to avoid high memory and slowdowns.
  - The first load downloads model weights and may take time; subsequent calls are cached.
- Compatibility:
  - Returns plain lists so downstream code (Chroma, SQLite mirror) can serialize them safely.
  - Keep the 'prefer' parameter for API compatibility with other embedding providers.
"""

from typing import List, Optional
import numpy as np
import threading

# SentenceTransformers is the core local embedding provider
from sentence_transformers import SentenceTransformer

# Thread-safe cache for loaded models
_model_cache = {}
_model_lock = threading.Lock()

def _get_local_model(model_name: str = "sentence-transformers/all-mpnet-base-v2", device: Optional[str] = None):
    """
    Load and cache a SentenceTransformer model for the requested device.

    model_name: Hugging Face model id known to sentence-transformers.
    device: 'cuda' or 'cpu' or None (auto-detect). When None, this auto-detects
            CUDA availability via torch and uses 'cuda' if available.
    Returns: an instantiated SentenceTransformer object (cached).
    """
    key = f"{model_name}|{device or 'auto'}"
    with _model_lock:
        if key in _model_cache:
            return _model_cache[key]

        # Auto-detect device if not provided
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                # If torch isn't available for detection, default to cpu
                device = "cpu"

        # SentenceTransformer accepts device strings like 'cuda' or 'cpu'
        # Passing device ensures model.parameters() are placed correctly
        model = SentenceTransformer(model_name, device=device)
        _model_cache[key] = model
        return model

def choose_embeddings(
    texts: List[str],
    prefer: str = "local",
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    batch_size: int = 32,
    device: Optional[str] = None,
) -> List[List[float]]:
    """
    Produce embeddings for a list of texts using a local sentence-transformers model.

    Parameters:
    - texts: list of input strings to embed.
    - prefer: kept for compatibility (this wrapper only supports 'local').
    - model_name: sentence-transformers model identifier to use.
    - batch_size: encoding batch size (tune for CPU/GPU).
    - device: explicit device string ('cuda' or 'cpu'). If None, auto-detects.

    Returns:
    - List of embeddings as plain Python lists (one list per input text).
    """
    if prefer != "local":
        raise ValueError("choose_embeddings currently supports only local embeddings (prefer='local')")

    if not isinstance(texts, (list, tuple)):
        raise TypeError("texts must be a list or tuple of strings")

    # Fast path: empty input -> empty output
    if len(texts) == 0:
        return []

    # Load (and cache) the model for the requested device/name
    model = _get_local_model(model_name=model_name, device=device)

    # encode -> returns numpy array when convert_to_numpy=True
    # show_progress_bar=False prevents clutter in Streamlit logs
    embs = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=False,
    )

    # Ensure we return plain Python lists (JSON-serializable)
    if isinstance(embs, np.ndarray):
        return embs.tolist()
    else:
        # Fallback if the encode returned list-like objects
        return [list(e) for e in embs]
    
    # Public wrapper for Streamlit / other callers to warm/cache the model.
def get_local_model(model_name: str = "sentence-transformers/all-mpnet-base-v2", device: Optional[str] = None):
    """
    Public wrapper that returns the cached SentenceTransformer instance.
    Use this from Streamlit (st.cache_resource) to warm and cache the model.
    """
    return _get_local_model(model_name=model_name, device=device)