# app/streamlit_app.py
"""
Streamlit front-end for the PDF -> ingest -> chunk -> embed -> index pipeline.

How it works:
- Upload PDFs via uploader. Files are saved temporarily to ./uploads/.
- On "Process uploaded files" the app will:
    1. Ingest (pypdf) into page-level records (optionally persist ndjson).
    2. Chunk pages -> chunk-level records.
    3. Embed chunks and upsert into Chroma + mirror metadata to SQLite via indexer.upsert_chunks.
- Query box embeds the query and retrieves top-k results via indexer.query.
- Provides simple controls for chunk size, overlap, provider, and index management.
"""

import os
import tempfile
import json
import streamlit as st
from pathlib import Path
from typing import List

# Use your modules
from app.ingestion import ingest_files
from app.chunking import chunk_records
from app.indexer import upsert_chunks, query, SQLITE_DB, CHROMA_DIR

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="PDF Semantic Search", layout="wide")

st.title("PDF Semantic Search — Upload & Index")

# Sidebar settings
st.sidebar.header("Pipeline settings")
max_tokens = st.sidebar.number_input("Chunk max tokens", min_value=100, max_value=2000, value=600, step=50)
overlap_tokens = st.sidebar.number_input("Chunk overlap tokens", min_value=0, max_value=500, value=80, step=10)
embedding_provider = st.sidebar.selectbox("Embedding provider", options=["local", "openai"], index=0)
batch_size = st.sidebar.number_input("Embedding batch size", min_value=1, max_value=512, value=32, step=1)

st.sidebar.markdown("Index management")
if st.sidebar.button("Clear SQLite metadata (metadata.db)"):
    if Path(SQLITE_DB).exists():
        os.remove(SQLITE_DB)
    st.sidebar.success("metadata.db removed (you may still have vectors in Chroma folder).")

if st.sidebar.button("Clear Chroma persistence folder"):
    import shutil
    if Path(CHROMA_DIR).exists():
        shutil.rmtree(CHROMA_DIR)
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    st.sidebar.success("Chroma persistence cleared")

# Local embedding model selection and device
import torch

# Model selector (add more variants if you want to experiment)
local_model = st.sidebar.selectbox(
    "Local embedding model",
    options=[
        "sentence-transformers/all-mpnet-base-v2",
        "sentence-transformers/all-distilroberta-v1",
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    ],
    index=0,
)

# Device selector: prefer auto-detect but allow override to cpu
default_device = "cuda" if torch.cuda.is_available() else "cpu"
device_choice = st.sidebar.selectbox("Device for embeddings", options=[default_device, "cpu"], index=0)

# Warm and cache the model in Streamlit so it doesn't reload on each interaction
@st.cache_resource
def get_local_model_for_streamlit(model_name, device):
    # calls the internal loader in app.embeddings (which you added)
    from app.embeddings import get_local_model
    return get_local_model(model_name=model_name, device=device)

# Call once to warm the model (this is fast if cached; first call may download weights)
# You can call this lazily before indexing too; calling here ensures Streamlit shows any model download errors early.
try:
    get_local_model_for_streamlit(local_model, device_choice)
    st.sidebar.success(f"Model ready on {device_choice}")
except Exception as e:
    st.sidebar.error(f"Model load failed: {e}")

# Upload area
st.header("Upload PDFs")
uploaded = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)

# Show previously uploaded files
existing = list(UPLOAD_DIR.glob("*.pdf"))
if existing:
    st.write(f"Previously uploaded PDFs ({len(existing)}):")
    for p in existing:
        st.write(f"- {p.name}")

if uploaded:
    st.write(f"Staged {len(uploaded)} file(s) for processing.")

# Process uploads
if st.button("Process uploaded files"):
    if not uploaded:
        st.error("No files uploaded. Use the uploader above.")
    else:
        status = st.empty()
        progress = st.progress(0)
        saved_paths: List[str] = []
        # Save files to uploads/ and process them
        for i, f in enumerate(uploaded, start=1):
            dest = UPLOAD_DIR / f.name
            with open(dest, "wb") as fh:
                fh.write(f.getbuffer())
            saved_paths.append(str(dest))
            status.text(f"Saved {f.name}")
            progress.progress(int(i / len(uploaded) * 10))

        # 1) Ingest: create page-level records and persist ndjson checkpoint
        status.text("Running ingestion (extracting pages)...")
        ndjson_path = "temp_ingest.ndjson"
        try:
            recs = ingest_files(saved_paths, output_ndjson=ndjson_path)
        except Exception as e:
            st.error(f"Ingestion failed: {e}")
            st.exception(e)
            st.stop()
        progress.progress(20)

        # 2) Chunk pages
        status.text("Chunking pages into token-aware chunks...")
        with open(ndjson_path, "r", encoding="utf-8") as fh:
            page_recs = [json.loads(line) for line in fh]
        chunks = chunk_records(page_recs, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
        # Write checkpoint
        with open("temp_chunks.ndjson", "w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        progress.progress(50)
        status.text(f"Produced {len(chunks)} chunks from {len(page_recs)} pages")

        # 3) Index chunks
        status.text("Indexing chunks (embedding + upsert to Chroma + mirror to SQLite)...")
        try:
            upsert_chunks(
    chunks,
    embedding_provider="local",
    batch_size=int(batch_size),
    embedding_model_name=local_model,
    embedding_device=device_choice,
)
        except Exception as e:
            st.error(f"Indexing failed: {e}")
            st.exception(e)
            st.stop()
        progress.progress(100)
        st.success("Processing complete. Chunks indexed and metadata mirrored to SQLite.")
        st.balloons()

st.markdown("---")
st.header("Search the index")

query_text = st.text_input("Enter question or keywords", value="Summarize the main findings")
top_k = st.slider("Top K", 1, 20, 5)

if st.button("Search"):
    if not query_text.strip():
        st.error("Enter a query first")
    else:
        with st.spinner("Running query..."):
            try:
                results = query(
    query_text,
    top_k=top_k,
    embedding_provider=embedding_provider,
    embedding_model_name=local_model,
    embedding_device=device_choice,
)

            except Exception as e:
                st.error(f"Query failed: {e}")
                st.exception(e)
                results = []

        st.write(f"Found {len(results)} results")
        for i, r in enumerate(results, start=1):
            st.subheader(f"Result {i} — score: {r.score}")
            md = r.metadata or {}
            st.write(f"Filename: **{md.get('filename')}** — page **{md.get('page_number')}** — doc_id **{md.get('doc_id')}**")
            st.write(r.document)
            if st.button(f"Show full page for {r.id}", key=f"show_{r.id}"):
                # Quick lookup to show full page-level text if present in SQLite
                import sqlite3
                conn = sqlite3.connect(SQLITE_DB)
                cur = conn.cursor()
                cur.execute("SELECT text FROM chunks WHERE chunk_id = ?", (r.id,))
                row = cur.fetchone()
                conn.close()
                if row:
                    st.text_area("Full chunk text", row[0], height=300)
                else:
                    st.info("Full chunk text not found in SQLite mirror; show document field instead.")
