"""
Retriever Module
Implements hybrid search: dense vector search + BM25 sparse retrieval with RRF fusion.
"""

import logging
import math
from typing import List, Optional, Dict, Any, Tuple
from src.ingestion.document_loader import Document
from src.embeddings.embedding_model import EmbeddingModel
from src.vectorstore.vector_db import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """
    Hybrid retriever combining dense (vector) and sparse (BM25) search.

    Retrieval Modes:
        - dense:  Pure vector similarity search
        - sparse: BM25 keyword search
        - hybrid: Reciprocal Rank Fusion (RRF) of both

    Example:
        retriever = Retriever(vector_store, embedding_model, mode="hybrid")
        docs = retriever.retrieve("What is RAG?", top_k=5)
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        mode: str = "hybrid",
        top_k: int = 5,
        score_threshold: Optional[float] = 0.3,
        rrf_k: int = 60,
    ):
        """
        Args:
            vector_store:    Initialized VectorStore instance.
            embedding_model: Initialized EmbeddingModel instance.
            mode:            Retrieval mode: 'dense', 'sparse', or 'hybrid'.
            top_k:           Number of top results to return.
            score_threshold: Minimum score for dense retrieval.
            rrf_k:           RRF constant (default 60, as per paper).
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.mode = mode
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.rrf_k = rrf_k
        self._bm25 = None
        self._bm25_docs: List[Document] = []

    def index_for_sparse(self, documents: List[Document]):
        """Build BM25 index from a document corpus."""
        try:
            from rank_bm25 import BM25Okapi
            tokenized = [doc.page_content.lower().split() for doc in documents]
            self._bm25 = BM25Okapi(tokenized)
            self._bm25_docs = documents
            logger.info(f"BM25 index built with {len(documents)} documents")
        except ImportError:
            raise ImportError("rank-bm25 required. Run: pip install rank-bm25")

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve relevant documents for a query.

        Args:
            query:   User query string.
            top_k:   Override default top_k.
            filters: Optional metadata filters.

        Returns:
            List of (Document, score) tuples, sorted by relevance descending.
        """
        k = top_k or self.top_k

        if self.mode == "dense":
            return self._dense_retrieve(query, k, filters)
        elif self.mode == "sparse":
            return self._sparse_retrieve(query, k)
        elif self.mode == "hybrid":
            return self._hybrid_retrieve(query, k, filters)
        else:
            raise ValueError(f"Unknown mode: {self.mode}. Choose: dense, sparse, hybrid")

    def _dense_retrieve(self, query: str, k: int, filters=None) -> List[Tuple[Document, float]]:
        query_embedding = self.embedding_model.embed_query(query)
        results = self.vector_store.similarity_search(
            query_embedding, top_k=k, score_threshold=self.score_threshold, filters=filters
        )
        logger.debug(f"Dense retrieval returned {len(results)} results")
        return results

    def _sparse_retrieve(self, query: str, k: int) -> List[Tuple[Document, float]]:
        if self._bm25 is None:
            raise RuntimeError("BM25 index not built. Call index_for_sparse() first.")
        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        results = [(self._bm25_docs[i], float(scores[i])) for i in top_indices if scores[i] > 0]
        logger.debug(f"Sparse retrieval returned {len(results)} results")
        return results

    def _hybrid_retrieve(self, query: str, k: int, filters=None) -> List[Tuple[Document, float]]:
        """Combine dense and sparse results using Reciprocal Rank Fusion."""
        dense_results = self._dense_retrieve(query, k * 2, filters)
        sparse_results = self._sparse_retrieve(query, k * 2) if self._bm25 else []

        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for rank, (doc, _) in enumerate(dense_results):
            key = doc.page_content[:100]
            rrf_scores[key] = rrf_scores.get(key, 0) + 1.0 / (self.rrf_k + rank + 1)
            doc_map[key] = doc

        for rank, (doc, _) in enumerate(sparse_results):
            key = doc.page_content[:100]
            rrf_scores[key] = rrf_scores.get(key, 0) + 1.0 / (self.rrf_k + rank + 1)
            doc_map[key] = doc

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        results = [(doc_map[key], score) for key, score in sorted_results]
        logger.debug(f"Hybrid retrieval returned {len(results)} results (RRF)")
        return results
