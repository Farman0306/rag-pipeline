"""
Reranker Module
Cross-encoder reranking to improve retrieval precision.
"""

import logging
from typing import List, Tuple, Optional
from src.ingestion.document_loader import Document

logger = logging.getLogger(__name__)


class Reranker:
    """
    Cross-encoder reranker to reorder retrieved documents by true relevance.

    Backends:
        - cross-encoder: sentence-transformers cross-encoder models (local)
        - cohere:        Cohere Rerank API

    Example:
        reranker = Reranker(backend="cross-encoder")
        reranked = reranker.rerank(query, retrieved_docs, top_n=3)
    """

    def __init__(
        self,
        backend: str = "cross-encoder",
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        top_n: int = 3,
    ):
        """
        Args:
            backend:    'cross-encoder' or 'cohere'.
            model_name: Model name. Defaults to best-in-class per backend.
            api_key:    Cohere API key (required for cohere backend).
            top_n:      Number of documents to return after reranking.
        """
        self.backend = backend.lower()
        self.top_n = top_n
        self.api_key = api_key
        _defaults = {
            "cross-encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "cohere": "rerank-english-v3.0",
        }
        self.model_name = model_name or _defaults.get(self.backend)
        self._model = None
        self._init_model()

    def _init_model(self):
        if self.backend == "cross-encoder":
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                logger.info(f"Cross-encoder reranker loaded: {self.model_name}")
            except ImportError:
                raise ImportError("sentence-transformers required. Run: pip install sentence-transformers")
        elif self.backend == "cohere":
            try:
                import cohere
                import os
                key = self.api_key or os.getenv("COHERE_API_KEY")
                if not key:
                    raise ValueError("COHERE_API_KEY is not set.")
                self._model = cohere.Client(key)
                logger.info(f"Cohere reranker initialized: {self.model_name}")
            except ImportError:
                raise ImportError("cohere required. Run: pip install cohere")
        else:
            raise ValueError(f"Unknown backend: {self.backend}. Choose: cross-encoder, cohere")

    def rerank(
        self,
        query: str,
        results: List[Tuple[Document, float]],
        top_n: Optional[int] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Rerank a list of retrieved (Document, score) pairs.

        Args:
            query:   The original user query.
            results: Retrieved documents with initial scores.
            top_n:   Number to return (overrides instance default).

        Returns:
            Reranked list of (Document, score) pairs.
        """
        n = top_n or self.top_n
        if not results:
            return []

        documents = [doc for doc, _ in results]

        if self.backend == "cross-encoder":
            pairs = [[query, doc.page_content] for doc in documents]
            scores = self._model.predict(pairs)
            ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
            logger.debug(f"Cross-encoder reranked {len(documents)} → top {n}")
            return [(doc, float(score)) for doc, score in ranked[:n]]

        elif self.backend == "cohere":
            response = self._model.rerank(
                query=query,
                documents=[doc.page_content for doc in documents],
                top_n=n,
                model=self.model_name,
            )
            reranked = []
            for hit in response.results:
                reranked.append((documents[hit.index], hit.relevance_score))
            logger.debug(f"Cohere reranked {len(documents)} → top {n}")
            return reranked

        return results[:n]
