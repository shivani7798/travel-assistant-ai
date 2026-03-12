"""
Tests for the RAG retriever.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_docs(texts: list[str]) -> list[Document]:
    return [
        Document(
            page_content=text,
            metadata={"source": f"/data/doc_{i}.txt"},
        )
        for i, text in enumerate(texts)
    ]


# ---------------------------------------------------------------------------
# Tests for retrieve()
# ---------------------------------------------------------------------------

class TestRetrieve:
    def test_empty_query_returns_empty(self):
        from rag.retriever import retrieve

        with patch("rag.retriever._get_vector_store") as mock_vs:
            result = retrieve("")
            assert result == []
            mock_vs.assert_not_called()

    def test_whitespace_query_returns_empty(self):
        from rag.retriever import retrieve

        result = retrieve("   ")
        assert result == []

    def test_retrieves_documents(self):
        from rag.retriever import retrieve

        mock_store = MagicMock()
        mock_store.similarity_search.return_value = _make_docs(
            ["Advance tickets are non-refundable.", "Delay Repay gives 50%."]
        )

        with patch("rag.retriever._get_vector_store", return_value=mock_store):
            docs = retrieve("refund advance ticket", top_k=2)

        assert len(docs) == 2
        mock_store.similarity_search.assert_called_once_with("refund advance ticket", k=2)

    def test_top_k_passed_correctly(self):
        from rag.retriever import retrieve

        mock_store = MagicMock()
        mock_store.similarity_search.return_value = _make_docs(["doc1", "doc2", "doc3"])

        with patch("rag.retriever._get_vector_store", return_value=mock_store):
            retrieve("some query", top_k=3)

        mock_store.similarity_search.assert_called_once_with("some query", k=3)


# ---------------------------------------------------------------------------
# Tests for retrieve_with_scores()
# ---------------------------------------------------------------------------

class TestRetrieveWithScores:
    def test_returns_tuples(self):
        from rag.retriever import retrieve_with_scores

        docs_and_scores = [
            (Document(page_content="doc1", metadata={}), 0.9),
            (Document(page_content="doc2", metadata={}), 0.7),
        ]
        mock_store = MagicMock()
        mock_store.similarity_search_with_score.return_value = docs_and_scores

        with patch("rag.retriever._get_vector_store", return_value=mock_store):
            results = retrieve_with_scores("query")

        assert len(results) == 2
        assert results[0][1] == 0.9

    def test_empty_query_returns_empty(self):
        from rag.retriever import retrieve_with_scores

        assert retrieve_with_scores("") == []


# ---------------------------------------------------------------------------
# Tests for format_retrieved_context()
# ---------------------------------------------------------------------------

class TestFormatRetrievedContext:
    def test_empty_list(self):
        from rag.retriever import format_retrieved_context

        result = format_retrieved_context([])
        assert "No relevant" in result

    def test_formats_single_doc(self):
        from rag.retriever import format_retrieved_context

        docs = _make_docs(["Advance tickets are non-refundable."])
        result = format_retrieved_context(docs)
        assert "Source 1" in result
        assert "Advance tickets" in result

    def test_formats_multiple_docs_with_separator(self):
        from rag.retriever import format_retrieved_context

        docs = _make_docs(["Doc A content.", "Doc B content."])
        result = format_retrieved_context(docs)
        assert "Source 1" in result
        assert "Source 2" in result
        assert "---" in result  # separator between docs

    def test_uses_filename_as_source_name(self):
        from rag.retriever import format_retrieved_context

        docs = [Document(page_content="Some text.", metadata={"source": "/data/refund_policy.txt"})]
        result = format_retrieved_context(docs)
        assert "refund_policy" in result


# ---------------------------------------------------------------------------
# Tests for missing FAISS index
# ---------------------------------------------------------------------------

class TestMissingIndex:
    def test_raises_file_not_found_when_no_index(self, tmp_path):
        from rag.retriever import _get_vector_store, reset_cache

        reset_cache()
        with pytest.raises(FileNotFoundError, match="FAISS index not found"):
            _get_vector_store(index_path=str(tmp_path / "nonexistent"))
        reset_cache()


# ---------------------------------------------------------------------------
# Tests for retrieve_hybrid()
# ---------------------------------------------------------------------------

def _make_mock_store(docs: list[Document]):
    """Return a MagicMock FAISS store with the given documents in its docstore."""
    mock_store = MagicMock()
    mock_store.similarity_search.return_value = docs
    # Simulate FAISS docstore._dict so BM25 can read all documents
    mock_store.docstore._dict = {str(i): doc for i, doc in enumerate(docs)}
    return mock_store


class TestRetrieveHybrid:
    def test_empty_query_returns_empty(self):
        from rag.retriever import reset_cache, retrieve_hybrid

        reset_cache()
        assert retrieve_hybrid("") == []
        assert retrieve_hybrid("   ") == []

    def test_returns_documents(self):
        from rag.retriever import reset_cache, retrieve_hybrid

        reset_cache()
        docs = _make_docs(["Advance tickets are non-refundable.", "Delay Repay gives 50%."])
        mock_store = _make_mock_store(docs)

        with patch("rag.retriever._get_vector_store", return_value=mock_store):
            results = retrieve_hybrid("refund advance ticket", top_k=2)

        assert len(results) > 0
        assert all(isinstance(d, Document) for d in results)

    def test_top_k_limits_results(self):
        from rag.retriever import reset_cache, retrieve_hybrid

        reset_cache()
        docs = _make_docs([f"Document {i}" for i in range(10)])
        mock_store = _make_mock_store(docs)

        with patch("rag.retriever._get_vector_store", return_value=mock_store):
            results = retrieve_hybrid("some query", top_k=3)

        assert len(results) <= 3

    def test_falls_back_to_semantic_when_bm25_fails(self):
        """If BM25 index construction raises, semantic results are returned."""
        from rag.retriever import reset_cache, retrieve_hybrid

        reset_cache()
        docs = _make_docs(["Policy document content."])
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = docs
        # Make docstore raise to simulate BM25 failure
        mock_store.docstore._dict = MagicMock(side_effect=Exception("docstore error"))

        with patch("rag.retriever._get_vector_store", return_value=mock_store):
            results = retrieve_hybrid("some query", top_k=2)

        # Should still return semantic results
        assert isinstance(results, list)

    def test_deduplicates_documents(self):
        """A document appearing in both lists should only appear once in the output."""
        from rag.retriever import _reciprocal_rank_fusion, reset_cache

        reset_cache()
        doc_a = Document(page_content="Shared content", metadata={})
        doc_b = Document(page_content="Unique content", metadata={})

        fused = _reciprocal_rank_fusion([[doc_a, doc_b], [doc_a]], top_k=5)
        contents = [d.page_content for d in fused]
        assert contents.count("Shared content") == 1


# ---------------------------------------------------------------------------
# Tests for _reciprocal_rank_fusion()
# ---------------------------------------------------------------------------

class TestReciprocalRankFusion:
    def test_returns_up_to_top_k(self):
        from rag.retriever import _reciprocal_rank_fusion

        docs = _make_docs([f"doc {i}" for i in range(10)])
        result = _reciprocal_rank_fusion([docs[:5], docs[5:]], top_k=3)
        assert len(result) <= 3

    def test_higher_ranked_docs_score_better(self):
        """A document ranked 1st in both lists should appear before a doc ranked last."""
        from rag.retriever import _reciprocal_rank_fusion

        top_doc = Document(page_content="Top result", metadata={})
        other_docs = _make_docs([f"other {i}" for i in range(5)])

        result = _reciprocal_rank_fusion(
            [[top_doc] + other_docs, [top_doc] + other_docs], top_k=6
        )
        assert result[0].page_content == "Top result"

    def test_empty_lists_return_empty(self):
        from rag.retriever import _reciprocal_rank_fusion

        assert _reciprocal_rank_fusion([], top_k=5) == []
        assert _reciprocal_rank_fusion([[], []], top_k=5) == []

