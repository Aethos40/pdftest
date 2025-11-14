# app/indexer.py
"""
Indexing helper: embed chunks, persist vectors to ChromaDB, mirror metadata to SQLite.

Primary functions:
- create_chroma_client: open or create a local Chroma collection.
- ensure_sqlite_schema: create a simple SQLite table for chunk metadata.
- upsert_chunks: take chunk records, embed them, upsert vectors+metadata into Chroma and rows into SQLite.
- query: run a similarity search (embedding query) and return enriched results with metadata.
"""

from __future__ import annotations
import os
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.config import Settings
from embeddings import embed_texts, embed_query

SQLITE_DB = "metadata.db"
CHROMA_DIR = "chroma_db"


@dataclass
class IndexResult:
    id: str
    score: Optional[float]
    metadata: Dict[str, Any]
    document: str


def create_chroma_client(
    persist_directory: str = CHROMA_DIR,
    collection_name: str = "pdf_chunks",
):
    """
    Create a ChromaDB client + collection using the new PersistentClient API.
    """
    os.makedirs(persist_directory, exist_ok=True)

    # New-style local client
    client = chromadb.PersistentClient(path=persist_directory)

    collection = client.get_or_create_collection(name=collection_name)
    return client, collection


def ensure_sqlite_schema(sqlite_path: str = SQLITE_DB) -> None:
    """
    Ensure an SQLite database exists with a 'chunks' table for metadata.
    """
    conn = sqlite3.connect(sqlite_path)
    try:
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
    finally:
        conn.close()


def upsert_chunks(
    chunk_records: List[Dict[str, Any]],
    collection,
    sqlite_path: str = SQLITE_DB,
) -> None:
    """
    Take chunk_records and upsert into Chroma + SQLite.

    Each chunk_record:
      {
        "doc_id": ...,
        "filename": ...,
        "page_number": ...,
        "chunk_id": ...,
        "text": ...,
        "token_count": ...,
        "filepath": ...,
        "created": ...,
        "modified": ...,
      }
    """
    if not chunk_records:
        return

    texts = [r.get("text", "") for r in chunk_records]
    vectors = embed_texts(texts)

    ids = [r["chunk_id"] for r in chunk_records]
    metadatas: List[Dict[str, Any]] = []
    for r in chunk_records:
        md = dict(r)
        md.pop("text", None)
        metadatas.append(md)

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas,
    )

    ensure_sqlite_schema(sqlite_path=sqlite_path)
    conn = sqlite3.connect(sqlite_path)
    try:
        cur = conn.cursor()
        rows = [
            (
                r["chunk_id"],
                r.get("doc_id"),
                r.get("filename"),
                r.get("page_number"),
                r.get("text"),
                r.get("token_count"),
                r.get("filepath"),
                r.get("created"),
                r.get("modified"),
            )
            for r in chunk_records
        ]
        cur.executemany(
            """
            INSERT OR REPLACE INTO chunks (
                chunk_id,
                doc_id,
                filename,
                page_number,
                text,
                token_count,
                filepath,
                created,
                modified
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def query(
    collection,
    query_text: str,
    top_k: int = 5,
) -> List[IndexResult]:
    """
    Run similarity search against the Chroma collection and return
    a list of IndexResult sorted by ascending distance (lower = more similar).
    """
    if not query_text.strip():
        return []

    q_emb = embed_query(query_text)

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["metadatas", "documents", "distances"],
    )

    out: List[IndexResult] = []

    if not results:
        return out

    ids = results.get("ids", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    docs = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for i, cid in enumerate(ids):
        md = metadatas[i] if i < len(metadatas) else {}
        doc = docs[i] if i < len(docs) else ""
        score = distances[i] if i < len(distances) else None
        out.append(
            IndexResult(
                id=cid,
                score=score,
                metadata=md,
                document=doc,
            )
        )

    out.sort(key=lambda r: r.score if r.score is not None else 1e9)
    return out
