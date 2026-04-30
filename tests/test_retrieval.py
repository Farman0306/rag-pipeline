"""Tests for retrieval modules using mocks."""

import pytest
from unittest.mock import MagicMock, patch
from src.ingestion.document_loader import Document
from src.retrieval.retriever import Retriever


class TestRetriever:

    def _make_retriever(self, mode="dense"):
        mock_store = MagicMock()
        mock_embed = MagicMock()
        mock_embed.embed_query.return_value = [0.1] * 384

        mock_store.similarity_search.return_value = [
            (Document(page_content="RAG stands for Retrieval-Augmented Generation.", metadata={"source": "a.txt"}), 0.92),
            (Document(page_content="LangGraph is a library for stateful LLM apps.", metadata={"source": "b.txt"}), 0.85),
        ]

        retriever = Retriever(
            vector_store=mock_store,
            embedding_model=mock_embed,
            mode=mode,
            top_k=5,
        )
        return retriever

    def test_dense_retrieve_returns_docs(self):
        retriever = self._make_retriever(mode="dense")
        results = retriever.retrieve("What is RAG?")
        assert len(results) == 2
        assert all(isinstance(doc, Document) for doc, _ in results)

    def test_hybrid_without_bm25_falls_back_to_dense(self):
        retriever = self._make_retriever(mode="hybrid")
        # BM25 not indexed — should still return dense results
        results = retriever.retrieve("What is RAG?")
        assert len(results) > 0

    def test_sparse_retrieve_raises_without_index(self):
        retriever = self._make_retriever(mode="sparse")
        with pytest.raises(RuntimeError, match="BM25 index not built"):
            retriever.retrieve("What is RAG?")

    def test_bm25_index_and_sparse_retrieve(self):
        retriever = self._make_retriever(mode="sparse")
        docs = [
            Document(page_content="RAG retrieval augmented generation pipeline", metadata={}),
            Document(page_content="LangGraph stateful AI workflow orchestration", metadata={}),
            Document(page_content="Vector database embedding similarity search", metadata={}),
        ]
        retriever.index_for_sparse(docs)
        results = retriever.retrieve("RAG pipeline retrieval", top_k=2)
        assert len(results) > 0
        # Top result should be the RAG-related doc
        assert "RAG" in results[0][0].page_content

    def test_retriever_unknown_mode_raises(self):
        retriever = self._make_retriever()
        retriever.mode = "invalid"
        with pytest.raises(ValueError, match="Unknown mode"):
            retriever.retrieve("test query")

    def test_rrf_fusion_deduplicates(self):
        """Hybrid RRF should deduplicate overlapping dense + sparse results."""
        mock_store = MagicMock()
        mock_embed = MagicMock()
        mock_embed.embed_query.return_value = [0.1] * 384

        shared_doc = Document(page_content="shared document content about RAG", metadata={"source": "shared.txt"})
        mock_store.similarity_search.return_value = [(shared_doc, 0.9)]

        retriever = Retriever(
            vector_store=mock_store,
            embedding_model=mock_embed,
            mode="hybrid",
            top_k=5,
        )
        retriever.index_for_sparse([shared_doc])
        results = retriever.retrieve("RAG document")

        # No duplicate docs in results
        contents = [doc.page_content for doc, _ in results]
        assert len(contents) == len(set(contents))
