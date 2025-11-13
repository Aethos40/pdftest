# app/indexer.py
"""
Indexing helper: embed chunks, persist vectors to ChromaDB, mirror metadata to SQLite.

Primary functions:
- create_chroma_client: open or create a local Chroma collection.
- ensure_sqlite_schema: create a simple SQLite table for chunk metadata.
- upsert_chunks: take chunk records, embed them, upsert vectors+metadata into Chroma and rows into SQLite.
- query: run a similarity search (embedding query) and return enriched results with metadata.

Notes:
- Chroma stores text + vector + arbitrary metadata per item. We still mirror to SQLite
  to allow complex SQL filters (dates, numbers, ranges) that are faster or easier in SQL.
- This example uses chromadb 0.3+ local API.
"""

import os
import sqlite3
import json
import math
from typing import Iterable, List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass

# Embedding helper (your module)
from .embeddings import choose_embeddings

# chromadb client
import chromadb
from chromadb.config import Settings

# Default locations (override with env vars if desired)
CHROMA_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
SQLITE_DB = os.getenv("SQLITE_DB_PATH", "./metadata.db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "pdf_chunks")

# Ensure directories exist
Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)

@dataclass
class IndexResult:
    id: str
    score: float
    metadata: Dict[str, Any]
    document: str


def create_chroma_client(persist_directory: str = CHROMA_DIR):
    """
    Create and return a chromadb client configured for local persistence.
    """
    client = chromadb.PersistentClient(path=persist_directory)
    return client


def ensure_sqlite_schema(sqlite_path: str = SQLITE_DB):
    """
    Ensure SQLite DB and simple schema exists. Table: chunks
    Columns:
      - chunk_id TEXT PRIMARY KEY
      - doc_id TEXT
      - filename TEXT
      - page_number INTEGER
      - text TEXT
      - token_count INTEGER
      - filepath TEXT
      - created TEXT
      - modified TEXT
    """
    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT,
            filename TEXT,
            page_number INTEGER,
            text TEXT,
            token_count INTEGER,
            filepath TEXT,
            created TEXT,
            modified TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def _sqlite_upsert_rows(rows: Iterable[Tuple], sqlite_path: str = SQLITE_DB):
    """
    Upsert rows into SQLite. Uses INSERT OR REPLACE for simplicity.
    Row order must match the schema in ensure_sqlite_schema.
    """
    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()
    cur.executemany(
        """
        INSERT OR REPLACE INTO chunks (
            chunk_id, doc_id, filename, page_number, text, token_count, filepath, created, modified
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        list(rows)
    )
    conn.commit()
    conn.close()


def upsert_chunks(
    chunk_records: Iterable[Dict[str, Any]],
    chroma_collection_name: str = CHROMA_COLLECTION_NAME,
    sqlite_path: str = SQLITE_DB,
    persist_directory: str = CHROMA_DIR,
    embedding_provider: str = "openai",
    batch_size: int = 64,
    embedding_model_name: str = "sentence-transformers/all-mpnet-base-v2",
    embedding_device: str = None,
):
    """
    Upsert chunk_records into Chroma and mirror metadata/text into SQLite.
    Accepts embedding_model_name and embedding_device for local embeddings.
    """
    # Ensure sqlite schema
    ensure_sqlite_schema(sqlite_path)

    # Build Chroma client and collection (create if missing)
    client = create_chroma_client(persist_directory=persist_directory)
    try:
        col = client.get_collection(name=chroma_collection_name)
    except Exception:
        col = client.create_collection(name=chroma_collection_name, metadata={"source": "pdf_app"})

    # Materialize records
    records = list(chunk_records)
    if not records:
        return 0

    # Prepare lists (preserve full record order for sqlite mirror)
    texts = [r.get("text", "") for r in records]
    ids = [r.get("chunk_id") for r in records]
    metadatas = [
        {
            "doc_id": r.get("doc_id"),
            "filename": r.get("filename"),
            "page_number": r.get("page_number"),
            "token_count": r.get("token_count"),
            "filepath": r.get("filepath"),
            "created": r.get("created"),
            "modified": r.get("modified"),
        }
        for r in records
    ]

    # Sanitize metadata values for Chroma
    def _sanitize(m):
        return {k: ("" if v is None else v) for k, v in m.items() if v is not None}

    metadatas = [_sanitize(m) for m in metadatas]

    total = len(texts)
    upserted = 0

    # Batch through the data, request embeddings per batch, then upsert
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_texts = texts[start:end]
        batch_ids = ids[start:end]
        batch_meta = metadatas[start:end]

        # Get embeddings for the batch
        if embedding_provider == "local":
            vectors = choose_embeddings(
                batch_texts,
                prefer="local",
                model_name=embedding_model_name,
                batch_size=len(batch_texts),
                device=embedding_device,
            )
        else:
            # Assume choose_embeddings can handle other providers; adapt here if not
            vectors = choose_embeddings(
                batch_texts,
                prefer=embedding_provider,
                model_name=embedding_model_name,
                batch_size=len(batch_texts),
                device=embedding_device,
            )

        # Ensure vectors align with batch size
        if len(vectors) != len(batch_texts):
            raise RuntimeError(f"Embedding size mismatch: expected {len(batch_texts)} vectors, got {len(vectors)}")

        # Upsert into Chroma (collection.upsert is idempotent)
        col.upsert(
            ids=batch_ids,
            metadatas=batch_meta,
            documents=batch_texts,
            embeddings=vectors,
        )

        upserted += len(batch_ids)

    # Persist Chroma to disk
    try:
        client.persist()
    except Exception:
        pass

    # Mirror metadata and full text to SQLite in one go (keeps the previous schema)
    rows = []
    for r in records:
        rows.append((
            r.get("chunk_id"),
            r.get("doc_id"),
            r.get("filename"),
            r.get("page_number"),
            r.get("text"),
            r.get("token_count"),
            r.get("filepath"),
            r.get("created"),
            r.get("modified"),
        ))
    _sqlite_upsert_rows(rows, sqlite_path=sqlite_path)

    print(f"Indexed {upserted} chunks into Chroma and mirrored metadata to SQLite.")
    return upserted

def query(
    query_text: str,
    top_k: int = 5,
    chroma_collection_name: str = CHROMA_COLLECTION_NAME,
    persist_directory: str = CHROMA_DIR,
    embedding_provider: str = "openai",
    embedding_model_name: str = "sentence-transformers/all-mpnet-base-v2",
    embedding_device: str = None,
) -> List[IndexResult]:
    """
    Query the index with a query_text. Accepts embedding model/device parameters
    so Streamlit can request local GPU embeddings if available.
    """
    client = create_chroma_client(persist_directory=persist_directory)
    col = client.get_collection(name=chroma_collection_name)

    # Embed the query
    q_vecs = choose_embeddings(
        [query_text],
        prefer=embedding_provider,
        model_name=embedding_model_name,
        batch_size=1,
        device=embedding_device,
    )
    if not q_vecs:
        return []
    q_vec = q_vecs[0]

    # Query Chroma
    results = col.query(
        query_embeddings=[q_vec],
        n_results=top_k,
        include=["metadatas", "documents", "distances", "data"],
    )

    out: List[IndexResult] = []
    if results:
        ids = results.get("ids", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        docs = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]
        for i, cid in enumerate(ids):
            md = metadatas[i] if i < len(metadatas) else {}
            doc = docs[i] if i < len(docs) else ""
            score = distances[i] if i < len(distances) else None
            out.append(IndexResult(id=cid, score=score, metadata=md, document=doc))
    return out