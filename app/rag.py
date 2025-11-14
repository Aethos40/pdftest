# app/rag.py
"""
RAG helpers: retrieve top chunks, build context, and construct prompts for an LLM.
"""

from __future__ import annotations
from typing import Callable, List, Tuple
import textwrap
from indexer import IndexResult, query as index_query


def retrieve_top_chunks(
    question: str,
    collection,
    top_k: int = 5,
) -> List[IndexResult]:
    """
    Thin wrapper around indexer.query to retrieve top-k chunks for a question.
    """
    return index_query(collection=collection, query_text=question, top_k=top_k)


def build_context(chunks: List[IndexResult]) -> str:
    """
    Build a readable context block from retrieved chunks, including
    filename and page number where available.
    """
    parts: List[str] = []
    for r in chunks:
        md = r.metadata or {}
        header = f"[{md.get('filename', 'Unknown file')} - page {md.get('page_number', '?')}]"
        body = r.document or ""
        parts.append(f"{header}\n{body}")
    return "\n\n".join(parts)


def truncate_context(context: str, max_chars: int = 12000) -> str:
    """
    Safeguard: trim very long context to avoid blowing up token limits.
    """
    if len(context) <= max_chars:
        return context
    return context[:max_chars] + "\n\n[Context truncated due to length.]"


def make_rag_prompt(question: str, context: str) -> str:
    """
    Construct a prompt for the LLM given a question and context.
    """
    base = f"""
    You are an assistant providing concise, high-quality answers about PDF documents.

    Base your answer ONLY on the provided CONTEXT.  
    If the answer is not present, say “I do not know.”

    Provide an **executive-summary style answer** in **up to two short paragraphs**.  You can include quotes from
    the source documents.
    Emphasize clarity and relevance. Avoid unnecessary detail or repetition. Do not refer to "the context", make your
    output sound more natural. 

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """
    return textwrap.dedent(base).strip()


def answer_question(
    question: str,
    collection,
    llm_call_fn: Callable[[str], str],
    top_k: int = 5,
    max_context_chars: int = 12000,
) -> Tuple[str, List[IndexResult], str]:
    """
    High-level helper for Streamlit or other callers.

    Returns:
      (answer, chunks, prompt)
    """
    chunks = retrieve_top_chunks(question, collection, top_k=top_k)
    context = build_context(chunks)
    context = truncate_context(context, max_chars=max_context_chars)
    prompt = make_rag_prompt(question, context)
    answer = llm_call_fn(prompt)
    return answer, chunks, prompt
