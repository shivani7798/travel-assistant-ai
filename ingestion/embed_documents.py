"""
Document Ingestion Pipeline
============================
Loads policy documents from disk, splits them into chunks,
generates HuggingFace embeddings, and persists a FAISS index
that is later used by the RAG retriever.

Usage:
    python -m ingestion.embed_documents
    python -m ingestion.embed_documents --docs-path ./data/trainline_policies
                                        --index-path ./vector_store
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ---------------------------------------------------------------------------
# Defaults (can be overridden via env vars or CLI args)
# ---------------------------------------------------------------------------
DEFAULT_DOCS_PATH = os.getenv("DOCS_PATH", "./data/trainline_policies")
DEFAULT_INDEX_PATH = os.getenv("VECTOR_STORE_PATH", "./vector_store")
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_documents(docs_path: str) -> list:
    """Load all .txt files from *docs_path* using LangChain's DirectoryLoader."""
    docs_dir = Path(docs_path)
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    loader = DirectoryLoader(
        str(docs_dir),
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True,
    )
    documents = loader.load()
    logger.info("Loaded %d document(s) from %s", len(documents), docs_dir)
    return documents


def split_documents(documents: list, chunk_size: int, chunk_overlap: int) -> list:
    """Split documents into overlapping chunks for better retrieval granularity."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(
        "Split %d document(s) into %d chunk(s) "
        "(chunk_size=%d, chunk_overlap=%d)",
        len(documents),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks


def build_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """Initialise the HuggingFace sentence-transformer embedding model."""
    logger.info("Loading embedding model: %s", model_name)
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return embeddings


def build_vector_store(chunks: list, embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Create a FAISS vector store from document chunks."""
    logger.info("Building FAISS vector store from %d chunks …", len(chunks))
    vector_store = FAISS.from_documents(chunks, embeddings)
    logger.info("FAISS vector store built successfully.")
    return vector_store


def save_vector_store(vector_store: FAISS, index_path: str) -> None:
    """Persist the FAISS index to disk."""
    Path(index_path).mkdir(parents=True, exist_ok=True)
    vector_store.save_local(index_path)
    logger.info("FAISS index saved to %s", index_path)


def run_ingestion(
    docs_path: str = DEFAULT_DOCS_PATH,
    index_path: str = DEFAULT_INDEX_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> FAISS:
    """
    Full ingestion pipeline: load → split → embed → index → save.

    Returns the in-memory FAISS vector store (useful for testing).
    """
    documents = load_documents(docs_path)
    chunks = split_documents(documents, chunk_size, chunk_overlap)
    embeddings = build_embeddings(embedding_model)
    vector_store = build_vector_store(chunks, embeddings)
    save_vector_store(vector_store, index_path)
    return vector_store


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed policy documents into FAISS.")
    parser.add_argument(
        "--docs-path",
        default=DEFAULT_DOCS_PATH,
        help="Path to the directory containing .txt policy documents.",
    )
    parser.add_argument(
        "--index-path",
        default=DEFAULT_INDEX_PATH,
        help="Path to save the FAISS index.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Character chunk size for document splitting.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Character overlap between consecutive chunks.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="HuggingFace model name for embeddings.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_ingestion(
        docs_path=args.docs_path,
        index_path=args.index_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model=args.embedding_model,
    )
