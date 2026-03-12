"""
Tests for the document ingestion pipeline.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_community.embeddings import FakeEmbeddings


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def sample_docs_dir(tmp_path: Path) -> Path:
    """Create a temporary directory with sample policy .txt files."""
    (tmp_path / "policy_a.txt").write_text(
        "REFUND POLICY\n\nAdvance tickets are non-refundable.\n"
        "Off-peak tickets can be refunded with a £10 admin fee.\n"
    )
    (tmp_path / "policy_b.txt").write_text(
        "DELAY REPAY\n\nIf your train is delayed by 15 minutes you get 25% back.\n"
        "If delayed by 30 minutes you receive 50% of the fare.\n"
    )
    return tmp_path


@pytest.fixture()
def index_dir(tmp_path: Path) -> Path:
    """Provide a temporary directory for the FAISS index."""
    return tmp_path / "vector_store"


@pytest.fixture()
def fake_embeddings():
    """Return a FakeEmbeddings instance that works offline."""
    return FakeEmbeddings(size=384)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLoadDocuments:
    def test_loads_txt_files(self, sample_docs_dir):
        from ingestion.embed_documents import load_documents

        docs = load_documents(str(sample_docs_dir))
        assert len(docs) == 2

    def test_raises_for_missing_directory(self):
        from ingestion.embed_documents import load_documents

        with pytest.raises(FileNotFoundError):
            load_documents("/nonexistent/path")


class TestSplitDocuments:
    def test_splits_into_chunks(self, sample_docs_dir):
        from ingestion.embed_documents import load_documents, split_documents

        docs = load_documents(str(sample_docs_dir))
        chunks = split_documents(docs, chunk_size=100, chunk_overlap=10)
        # Each document should produce at least 1 chunk
        assert len(chunks) >= len(docs)

    def test_chunk_size_respected(self, sample_docs_dir):
        from ingestion.embed_documents import load_documents, split_documents

        docs = load_documents(str(sample_docs_dir))
        chunk_size = 50
        chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=0)
        # Most chunks should be at or below the chunk size
        oversized = [c for c in chunks if len(c.page_content) > chunk_size * 2]
        assert len(oversized) == 0


class TestBuildEmbeddings:
    def test_creates_embedding_model(self):
        """Verify build_embeddings returns a model with embed_query capability."""
        # Mock the HuggingFaceEmbeddings to avoid network call
        with patch("ingestion.embed_documents.HuggingFaceEmbeddings") as mock_cls:
            mock_cls.return_value = FakeEmbeddings(size=384)
            from ingestion.embed_documents import build_embeddings
            embeddings = build_embeddings("sentence-transformers/all-MiniLM-L6-v2")
        assert embeddings is not None
        result = embeddings.embed_query("test query")
        assert isinstance(result, list)
        assert len(result) > 0


class TestRunIngestion:
    def test_full_pipeline(self, sample_docs_dir, index_dir):
        """Full ingestion pipeline using FakeEmbeddings to avoid network call."""
        with patch("ingestion.embed_documents.HuggingFaceEmbeddings") as mock_cls:
            mock_cls.return_value = FakeEmbeddings(size=384)
            from ingestion.embed_documents import run_ingestion

            vector_store = run_ingestion(
                docs_path=str(sample_docs_dir),
                index_path=str(index_dir),
                chunk_size=100,
                chunk_overlap=10,
            )
        assert vector_store is not None
        # Index should be persisted to disk
        assert (index_dir / "index.faiss").exists()
        assert (index_dir / "index.pkl").exists()

    #@pytest.mark.skip(reason="FAISS instability on MacOS CI")
    @pytest.mark.skipif(sys.platform == "darwin", reason="MacOS issue")
    def test_index_searchable(self, sample_docs_dir, index_dir):
        """Verify the built index can be searched."""
        with patch("ingestion.embed_documents.HuggingFaceEmbeddings") as mock_cls:
            mock_cls.return_value = FakeEmbeddings(size=384)
            from ingestion.embed_documents import run_ingestion

            vector_store = run_ingestion(
                docs_path=str(sample_docs_dir),
                index_path=str(index_dir),
                chunk_size=100,
                chunk_overlap=10,
            )
        # FakeEmbeddings returns random vectors so similarity is meaningless,
        # but the index must be searchable without errors.
        results = vector_store.similarity_search("refund advance ticket", k=2)
        assert isinstance(results, list)

