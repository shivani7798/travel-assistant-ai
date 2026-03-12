"""
RAG Retriever
=============
Loads the persisted FAISS vector store and exposes a simple
``retrieve(query)`` function used by the agent tools.

The retriever is initialised lazily (on first use) and cached
in module-level state so that the embedding model is loaded
only once per process.

Hybrid search (``retrieve_hybrid``) combines dense FAISS vector search with
sparse BM25 keyword search, fusing the result lists using Reciprocal Rank
Fusion (RRF) for improved recall and precision.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_INDEX_PATH = os.getenv("VECTOR_STORE_PATH", "./vector_store")
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_TOP_K = int(os.getenv("RETRIEVER_TOP_K", "4"))
# RRF constant – higher values reduce the impact of high ranks
_RRF_K = 60

# Module-level cache
_vector_store: Optional[FAISS] = None
_embeddings: Optional[HuggingFaceEmbeddings] = None
# BM25 index and its associated documents (populated lazily from the FAISS store)
_bm25_index: Optional[BM25Okapi] = None
_bm25_docs: Optional[list[Document]] = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Return (and cache) a HuggingFace embedding model instance."""
    global _embeddings
    if _embeddings is None:
        logger.info("Loading embedding model: %s", model_name)
        _embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def _get_vector_store(
    index_path: str = DEFAULT_INDEX_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> FAISS:
    """Return (and cache) the FAISS vector store loaded from disk."""
    global _vector_store
    if _vector_store is None:
        resolved = Path(index_path)
        if not resolved.exists():
            raise FileNotFoundError(
                f"FAISS index not found at '{resolved}'. "
                "Run `python -m ingestion.embed_documents` first to build the index."
            )
        embeddings = _get_embeddings(embedding_model)
        logger.info("Loading FAISS index from %s …", resolved)
        _vector_store = FAISS.load_local(
            str(resolved),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("FAISS index loaded successfully.")
    return _vector_store


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    index_path: str = DEFAULT_INDEX_PATH,
) -> list[Document]:
    """
    Retrieve the *top_k* most relevant document chunks for *query*.

    Parameters
    ----------
    query:
        The user's natural-language query.
    top_k:
        Number of chunks to return (default: ``RETRIEVER_TOP_K`` env var, or 4).
    index_path:
        Path to the FAISS index directory (default: ``VECTOR_STORE_PATH`` env var).

    Returns
    -------
    list[Document]
        A list of LangChain ``Document`` objects ordered by relevance (most
        relevant first).
    """
    if not query or not query.strip():
        return []

    vector_store = _get_vector_store(index_path)
    docs = vector_store.similarity_search(query, k=top_k)
    logger.debug("Retrieved %d documents for query: %r", len(docs), query[:80])
    return docs


def retrieve_with_scores(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    index_path: str = DEFAULT_INDEX_PATH,
) -> list[tuple[Document, float]]:
    """
    Like :func:`retrieve` but also returns the similarity score for each chunk.

    Returns
    -------
    list[tuple[Document, float]]
        ``(document, similarity_score)`` pairs, most relevant first.
    """
    if not query or not query.strip():
        return []

    vector_store = _get_vector_store(index_path)
    return vector_store.similarity_search_with_score(query, k=top_k)


def reset_cache() -> None:
    """Clear the module-level cache (useful in tests)."""
    global _vector_store, _embeddings, _bm25_index, _bm25_docs
    _vector_store = None
    _embeddings = None
    _bm25_index = None
    _bm25_docs = None


def _get_bm25_index(
    index_path: str = DEFAULT_INDEX_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> tuple[BM25Okapi, list[Document]]:
    """Return (and cache) a BM25 index built from the FAISS document store."""
    global _bm25_index, _bm25_docs
    if _bm25_index is None:
        vector_store = _get_vector_store(index_path, embedding_model)
        # Retrieve all stored documents from the FAISS docstore
        all_docs = list(vector_store.docstore._dict.values())
        if not all_docs:
            raise ValueError("FAISS docstore is empty; cannot build BM25 index.")
        tokenised = [doc.page_content.lower().split() for doc in all_docs]
        _bm25_index = BM25Okapi(tokenised)
        _bm25_docs = all_docs
        logger.info("BM25 index built with %d documents.", len(all_docs))
    return _bm25_index, _bm25_docs  # type: ignore[return-value]


def _reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    top_k: int,
    k: int = _RRF_K,
) -> list[Document]:
    """
    Merge multiple ranked document lists using Reciprocal Rank Fusion.

    Each document's RRF score is the sum of ``1 / (k + rank)`` across all
    lists, where *rank* starts at 1.  Documents are deduplicated by
    ``page_content`` before scoring.

    Parameters
    ----------
    ranked_lists:
        A list of ranked document lists (e.g. from FAISS and BM25).
    top_k:
        Maximum number of results to return.
    k:
        RRF smoothing constant (default 60 is well-established in literature).
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = doc.page_content
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            doc_map[key] = doc

    fused = sorted(doc_map.values(), key=lambda d: scores[d.page_content], reverse=True)
    return fused[:top_k]


def retrieve_hybrid(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    index_path: str = DEFAULT_INDEX_PATH,
) -> list[Document]:
    """
    Hybrid retrieval combining dense FAISS search with sparse BM25 keyword
    search, fused via Reciprocal Rank Fusion (RRF).

    This typically outperforms pure semantic or pure keyword search because it
    captures both conceptual similarity *and* exact keyword matches.

    Parameters
    ----------
    query:
        The user's natural-language query.
    top_k:
        Number of final fused results to return.
    index_path:
        Path to the FAISS index directory.

    Returns
    -------
    list[Document]
        De-duplicated, fused results ordered by RRF score.
    """
    if not query or not query.strip():
        return []

    fetch_k = top_k * 2  # Fetch more candidates before fusion

    # --- Dense retrieval (FAISS) ---
    semantic_docs = retrieve(query, top_k=fetch_k, index_path=index_path)

    # --- Sparse retrieval (BM25) ---
    try:
        bm25, all_docs = _get_bm25_index(index_path)
        tokenised_query = query.lower().split()
        scores = bm25.get_scores(tokenised_query)
        # Pair each doc with its BM25 score and sort descending
        scored = sorted(
            zip(all_docs, scores), key=lambda x: x[1], reverse=True
        )
        bm25_docs = [doc for doc, _ in scored[:fetch_k]]
    except Exception as exc:  # noqa: BLE001
        logger.warning("BM25 retrieval failed, falling back to semantic only: %s", exc)
        bm25_docs = []

    if not bm25_docs:
        return semantic_docs[:top_k]

    # --- Reciprocal Rank Fusion ---
    fused = _reciprocal_rank_fusion([semantic_docs, bm25_docs], top_k=top_k)
    logger.debug(
        "Hybrid retrieval: %d semantic + %d BM25 → %d fused (query=%r)",
        len(semantic_docs),
        len(bm25_docs),
        len(fused),
        query[:80],
    )
    return fused


def format_retrieved_context(docs: list[Document]) -> str:
    """
    Format a list of retrieved documents into a single context string
    suitable for injection into an LLM prompt.
    """
    if not docs:
        return "No relevant documents found."

    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        # Simplify the source path to just the filename
        source_name = Path(source).stem if source != "unknown" else "unknown"
        parts.append(f"[Source {i}: {source_name}]\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(parts)
