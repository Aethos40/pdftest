# app/streamlit_app.py
"""
Streamlit front-end for the PDF -> ingest -> chunk -> embed -> index pipeline.

Features:
- Upload PDFs, ingest, chunk, embed, and index in Chroma + SQLite.
- "Search the index" = semantic search over chunks.
- "Ask questions with LLM (RAG)" = retrieve top chunks and ask an LLM
  (OpenAI or local Ollama) to synthesize an answer.
"""

import os
import sys
import json
import sqlite3
from pathlib import Path
from typing import List

# Ensure the project root is importable as a package
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
from openai import OpenAI
import ollama

from ingestion import ingest_files
from chunking import chunk_records
from app import indexer
from app import rag

# ---------- Config / setup ----------

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="PDF Semantic Search", layout="wide")
st.title("PDF Semantic Search — Upload, Index, and Ask Questions")

# ---------- LLM providers ----------

openai_client = None
if "OPENAI_API_KEY" in os.environ and os.environ["OPENAI_API_KEY"].strip():
    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def call_openai_llm(prompt: str, model_name: str) -> str:
    """
    Call OpenAI Chat Completions.

    If there is no API key / client configured, return a friendly message
    instead of raising an exception.
    """
    if openai_client is None:
        return (
            "❌ OpenAI is not configured. No OPENAI_API_KEY found in the environment. "
            "Please set it, or select 'Ollama (local)' as the provider."
        )

    response = openai_client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant answering questions about PDF documents.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()

def call_ollama_llm(prompt: str, model_name: str) -> str:
    """
    Call a local LLM served by Ollama. No API key needed.
    """
    response = ollama.chat(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant answering questions about PDF documents.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    return response["message"]["content"].strip()


@st.cache_resource
def get_index():
    """
    Create (or open) the Chroma index and return (client, collection).
    """
    client, collection = indexer.create_chroma_client(
        persist_directory=indexer.CHROMA_DIR,
        collection_name="pdf_chunks",
    )
    return client, collection


chroma_client, collection = get_index()

# ---------- Sidebar settings ----------

st.sidebar.header("Chunking & Index Settings")
max_tokens = st.sidebar.number_input(
    "Chunk max tokens", min_value=100, max_value=2000, value=600, step=50
)
overlap_tokens = st.sidebar.number_input(
    "Chunk overlap tokens", min_value=0, max_value=500, value=80, step=10
)

st.sidebar.markdown("### LLM Provider")

has_openai_key = "OPENAI_API_KEY" in os.environ and os.environ["OPENAI_API_KEY"].strip() != ""

provider_options = ["Ollama (local)"]
if has_openai_key:
    provider_options.append("OpenAI")

llm_provider = st.sidebar.selectbox(
    "LLM Provider",
    provider_options,
    index=0,
)

ollama_model_name = st.sidebar.text_input(
    "Ollama model name", value="llama3.2"
)

openai_model_name = st.sidebar.text_input(
    "OpenAI model name", value="gpt-4o-mini"
)

st.sidebar.markdown("### Index management")

if st.sidebar.button("Clear SQLite metadata (metadata.db)"):
    if Path(indexer.SQLITE_DB).exists():
        os.remove(indexer.SQLITE_DB)
        st.sidebar.success("metadata.db removed.")
    else:
        st.sidebar.info("metadata.db does not exist.")

if st.sidebar.button("Clear Chroma persistence folder"):
    import shutil

    try:
        # 1. Close the current Chroma client if loaded
        if "chroma_client" in st.session_state:
            try:
                st.session_state["chroma_client"].reset()  # new Chroma API cleanup
            except Exception:
                pass

        # 2. Try to delete the folder
        if Path(indexer.CHROMA_DIR).exists():
            shutil.rmtree(indexer.CHROMA_DIR)

        # 3. Recreate
        Path(indexer.CHROMA_DIR).mkdir(parents=True, exist_ok=True)

        # 4. Recreate index (new fresh client & collection)
        st.cache_resource.clear()
        chroma_client, collection = get_index()

        st.sidebar.success("Chroma persistence cleared and reinitialized.")

    except PermissionError:
        st.sidebar.error(
            "Windows is preventing Chroma from being deleted because it is locked.\n"
            "Try closing the Chroma client first or restart Streamlit."
        )
        
st.sidebar.info(
    "After clearing the index, re-upload and re-process PDFs to rebuild embeddings."
)

# ---------- Upload area ----------

st.header("Upload PDFs")
uploaded = st.file_uploader(
    "Choose PDF files", type=["pdf"], accept_multiple_files=True
)

existing = list(UPLOAD_DIR.glob("*.pdf"))
if existing:
    st.write(f"Previously uploaded PDFs ({len(existing)}):")
    for p in existing:
        st.write(f"- {p.name}")

if uploaded:
    st.write(f"Staged {len(uploaded)} file(s) for processing.")

# ---------- Process uploads ----------

if st.button("Process uploaded files"):
    if not uploaded:
        st.error("No files uploaded. Use the uploader above.")
    else:
        status = st.empty()
        progress = st.progress(0)
        saved_paths: List[str] = []

        # Save files
        for i, f in enumerate(uploaded, start=1):
            dest = UPLOAD_DIR / f.name
            with open(dest, "wb") as fh:
                fh.write(f.getbuffer())
            saved_paths.append(str(dest))
            status.text(f"Saved {f.name}")
            progress.progress(int(i / len(uploaded) * 20))

        # 1) Ingest
        status.text("Running ingestion (extracting pages)...")
        ndjson_path = "temp_ingest.ndjson"
        try:
            recs = ingest_files(saved_paths, output_ndjson=ndjson_path)
        except Exception as e:
            st.error(f"Ingestion failed: {e}")
            st.exception(e)
            st.stop()
        progress.progress(35)

        # 2) Chunk
        status.text("Chunking pages into token-aware chunks...")
        with open(ndjson_path, "r", encoding="utf-8") as fh:
            page_recs = [json.loads(line) for line in fh]
        chunks = chunk_records(
            page_recs,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

        with open("temp_chunks.ndjson", "w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")

        progress.progress(65)
        status.text(f"Produced {len(chunks)} chunks from {len(page_recs)} pages")

        # 3) Index chunks
        status.text(
            "Indexing chunks (embedding + upsert to Chroma + mirror to SQLite)..."
        )
        try:
            indexer.upsert_chunks(
                chunks,
                collection=collection,
                sqlite_path=indexer.SQLITE_DB,
            )
        except Exception as e:
            st.error(f"Indexing failed: {e}")
            st.exception(e)
            st.stop()

        progress.progress(100)
        st.success(
            "Processing complete. Chunks indexed and metadata mirrored to SQLite."
        )
        st.balloons()

# ---------- Semantic search (debug) ----------

st.markdown("---")
st.header("Search the index (semantic search only)")

query_text = st.text_input(
    "Enter question or keywords (semantic search only)",
    value="Summarize the main findings",
)
top_k = st.slider("Top K (number of chunks)", 1, 20, 5)

if st.button("Search"):
    if not query_text.strip():
        st.error("Enter a query first")
    else:
        with st.spinner("Running semantic search..."):
            try:
                results = indexer.query(
                    collection=collection,
                    query_text=query_text,
                    top_k=top_k,
                )
            except Exception as e:
                st.error(f"Query failed: {e}")
                st.exception(e)
                results = []

        st.write(f"Found {len(results)} result chunk(s).")
        for i, r in enumerate(results, start=1):
            st.subheader(f"Result {i} — distance: {r.score}")
            md = r.metadata or {}
            st.write(
                f"Filename: **{md.get('filename')}** — "
                f"page **{md.get('page_number')}** — "
                f"doc_id **{md.get('doc_id')}**"
            )
            st.write(r.document)

            if st.button(f"Show full chunk text for {r.id}", key=f"show_{r.id}"):
                conn = sqlite3.connect(indexer.SQLITE_DB)
                cur = conn.cursor()
                cur.execute(
                    "SELECT text FROM chunks WHERE chunk_id = ?", (r.id,)
                )
                row = cur.fetchone()
                conn.close()
                if row:
                    st.text_area("Full chunk text", row[0], height=300)
                else:
                    st.info(
                        "Full chunk text not found in SQLite mirror; "
                        "showing Chroma document field instead."
                    )

# ---------- RAG (OpenAI / Ollama) ----------

st.markdown("---")
st.header("Ask questions with LLM (RAG)")

question = st.text_area(
    "Ask a question about your indexed PDFs:", key="rag_question"
)
rag_top_k = st.slider(
    "Number of chunks to retrieve for context",
    min_value=3,
    max_value=15,
    value=5,
    step=1,
)

if st.button("Ask LLM", key="ask_llm_button"):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        # Choose provider
        if llm_provider.startswith("OpenAI"):
            llm_fn = lambda prompt: call_openai_llm(prompt, openai_model_name)
        else:
            llm_fn = lambda prompt: call_ollama_llm(prompt, ollama_model_name)

        try:
            with st.spinner("Retrieving context and querying LLM..."):
                answer, chunks, prompt_used = rag.answer_question(
                    question=question,
                    collection=collection,
                    llm_call_fn=llm_fn,
                    top_k=rag_top_k,
                )

            st.subheader("Answer")
            st.write(answer)

            with st.expander("Show retrieved chunks (sources)"):
                for i, r in enumerate(chunks, start=1):
                    md = r.metadata or {}
                    st.markdown(
                        f"**Source {i}:** {md.get('filename', 'Unknown file')} "
                        f"(page {md.get('page_number', '?')})"
                    )
                    st.write(r.document)
                    st.markdown("---")

            with st.expander("Show full prompt sent to LLM (debug)"):
                st.code(prompt_used)
        except Exception as e:
            st.error(f"Error while answering question: {e}")
            st.exception(e)
