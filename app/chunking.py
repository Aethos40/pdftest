# app/chunking.py
"""
Token-aware chunker for document text.

Responsibilities:
- Split text into human-friendly pieces (sentences/paragraphs) without heavy NLP deps.
- Use tiktoken to measure token counts for a chosen encoding.
- Produce chunks that respect a max token limit and include overlap for context continuity.
- Expose a helper to convert page-level records into chunk-level records.
"""

import re
from typing import List, Dict, Any, Iterable, Optional
import tiktoken
import hashlib

# Encoding chosen to approximate OpenAI tokenization behavior.
# Change if you target a different model whose encoding differs.
ENCODING_NAME = "cl100k_base"


def sentence_split(text: str) -> List[str]:
    """
    Lightweight splitter:
    - Normalizes line breaks.
    - Splits on blank lines and on common sentence-ending punctuation.
    - Returns a list of sentence/paragraph blocks (no NLP dependency).
    """
    if not text:
        return []

    # Normalize newlines and split on double-newline (paragraph) first
    text = text.replace("\r\n", "\n").strip()
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

    blocks: List[str] = []
    for para in paragraphs:
        # Split paragraph into sentences on punctuation followed by whitespace + capital/number.
        sentences = re.split(r'(?<=[\.\?\!])\s+(?=[A-Z0-9])', para)
        for s in sentences:
            s = s.strip()
            if s:
                blocks.append(s)
    return blocks


def _get_encoder(encoding_name: str = ENCODING_NAME):
    """
    Return tiktoken encoding instance.
    """
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        # Fall back to a safe default if encoding unavailable
        return tiktoken.get_encoding("cl100k_base")


def chunk_text(
    text: str,
    max_tokens: int = 800,
    overlap_tokens: int = 80,
    encoding_name: str = ENCODING_NAME
) -> List[str]:
    """
    Produce a list of chunk texts from a single long text.

    Strategy:
    - Split text into sentence/paragraph blocks.
    - Greedily pack blocks until max_tokens reached.
    - When flushing, retain overlap_tokens worth of text (approx) for the next chunk.
    - If a single block exceeds max_tokens, split by approximate character lengths as fallback.
    """
    if not text:
        return []

    encoder = _get_encoder(encoding_name)
    pieces = sentence_split(text)
    chunks: List[str] = []

    current: List[str] = []
    current_token_count = 0

    def flush_current():
        if current:
            chunks.append(" ".join(current))

    for piece in pieces:
        piece_tokens = len(encoder.encode(piece))

        # If a single piece is larger than max_tokens, fall back to char-based slicing
        if piece_tokens > max_tokens:
            # flush anything in progress first
            if current:
                flush_current()
                current = []
                current_token_count = 0

            # approximate character count for a token and slice
            approx_chars_per_token = max(1, int(len(piece) / piece_tokens))
            approx_chars = max(200, approx_chars_per_token * max_tokens)
            start = 0
            while start < len(piece):
                seg = piece[start:start + approx_chars]
                seg = seg.strip()
                if seg:
                    chunks.append(seg)
                start += approx_chars
            continue

        # If current fits this piece, append
        if current_token_count + piece_tokens <= max_tokens:
            current.append(piece)
            current_token_count += piece_tokens
        else:
            # flush current chunk
            flush_current()

            # prepare overlap: take last overlap_tokens tokens from previous chunk if possible
            overlap_text = ""
            if overlap_tokens > 0 and chunks:
                last_chunk = chunks[-1]
                last_enc = encoder.encode(last_chunk)
                if len(last_enc) > overlap_tokens:
                    # approximate: map last N tokens back to characters by decoding slice of tokens
                    try:
                        # tiktoken can decode token ids back to text
                        tail_token_ids = last_enc[-overlap_tokens:]
                        overlap_text = encoder.decode(tail_token_ids)
                    except Exception:
                        # fallback to last ~overlap_tokens*4 characters
                        overlap_text = last_chunk[-(overlap_tokens * 4):]
                else:
                    overlap_text = last_chunk

            # start new chunk with overlap (if any) and current piece
            current = [overlap_text] if overlap_text else []
            current_token_count = len(encoder.encode(overlap_text)) if overlap_text else 0
            current.append(piece)
            current_token_count += piece_tokens

    # final flush
    flush_current()
    return chunks

def make_chunk_id(doc_id, page_number, chunk_idx):
    base = f"{doc_id}||{page_number}||{chunk_idx}"
    h = hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]
    return f"{h}__p{page_number}__c{chunk_idx}"



def chunk_records(
    records: Iterable[Dict[str, Any]],
    max_tokens: int = 800,
    overlap_tokens: int = 80,
    encoding_name: str = ENCODING_NAME
) -> List[Dict[str, Any]]:
    """
    Convert an iterable of page-level records into chunk-level records.

    Input record SHOULD contain:
      - doc_id, filename, page_number, text (page text)

    Returns list of dicts with:
      - doc_id, filename, page_number, chunk_id, text, token_count
    """
    encoder = _get_encoder(encoding_name)
    out: List[Dict[str, Any]] = []
    for rec in records:
        text = rec.get("text", "")
        if not text or not text.strip():
            continue
        chunks = chunk_text(text, max_tokens=max_tokens, overlap_tokens=overlap_tokens, encoding_name=encoding_name)
        for i, c in enumerate(chunks):
            out.append({
                "doc_id": rec.get("doc_id"),
                "filename": rec.get("filename"),
                "page_number": rec.get("page_number"),
                "chunk_id": make_chunk_id(rec.get("doc_id"), rec.get("page_number"), i+1),
                "text": c,
                "token_count": len(encoder.encode(c))
            })
    return out