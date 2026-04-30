"""
Embedding Model Module
Supports OpenAI, HuggingFace (sentence-transformers), and Ollama embeddings.
"""

import logging
import hashlib
import numpy as np
from typing import List, Optional, Union
from src.ingestion.document_loader import Document

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """
    Unified embedding interface supporting multiple providers.

    Providers:
        - openai:      OpenAI text-embedding-3-small / text-embedding-3-large
        - huggingface: Any sentence-transformers model (local)
        - ollama:      Local Ollama embeddings (e.g. nomic-embed-text)

    Example:
        model = EmbeddingModel(provider="huggingface", model_name="all-MiniLM-L6-v2")
        embeddings = model.embed_documents(docs)
    """

    def __init__(
        self,
        provider: str = "huggingface",
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        batch_size: int = 32,
        device: str = "cpu",
    ):
        """
        Args:
            provider:   Embedding provider ('openai', 'huggingface', 'ollama').
            model_name: Model name/ID. Defaults per provider if not set.
            api_key:    API key (required for OpenAI).
            batch_size: Number of texts to embed in one batch.
            device:     Device for local models ('cpu' or 'cuda').
        """
        self.provider = provider.lower()
        self.batch_size = batch_size
        self.device = device

        _defaults = {
            "openai": "text-embedding-3-small",
            "huggingface": "sentence-transformers/all-MiniLM-L6-v2",
            "ollama": "nomic-embed-text",
        }
        self.model_name = model_name or _defaults.get(self.provider, "all-MiniLM-L6-v2")
        self.api_key = api_key
        self._model = None
        self._init_model()

    def _init_model(self):
        if self.provider == "openai":
            self._init_openai()
        elif self.provider == "huggingface":
            self._init_huggingface()
        elif self.provider == "ollama":
            logger.info(f"Using Ollama embedding model: {self.model_name}")
        else:
            raise ValueError(f"Unknown provider: {self.provider}. Choose from: openai, huggingface, ollama")

    def _init_openai(self):
        try:
            from openai import OpenAI
            import os
            key = self.api_key or os.getenv("OPENAI_API_KEY")
            if not key:
                raise ValueError("OPENAI_API_KEY is not set.")
            self._model = OpenAI(api_key=key)
            logger.info(f"OpenAI embedding model initialized: {self.model_name}")
        except ImportError:
            raise ImportError("openai package required. Run: pip install openai")

    def _init_huggingface(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self.embedding_dim = self._model.get_sentence_embedding_dimension()
            logger.info(f"HuggingFace model loaded: {self.model_name} (dim={self.embedding_dim})")
        except ImportError:
            raise ImportError("sentence-transformers required. Run: pip install sentence-transformers")

    def embed_documents(self, documents: List[Document]) -> List[List[float]]:
        """
        Embed a list of Document objects.

        Args:
            documents: List of Document objects.

        Returns:
            List of embedding vectors (one per document).
        """
        texts = [doc.page_content for doc in documents]
        return self.embed_texts(texts)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of raw text strings."""
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            embeddings = self._embed_batch(batch)
            all_embeddings.extend(embeddings)
        logger.info(f"Embedded {len(texts)} texts using {self.provider}/{self.model_name}")
        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string."""
        return self._embed_batch([query])[0]

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        if self.provider == "openai":
            response = self._model.embeddings.create(input=texts, model=self.model_name)
            return [item.embedding for item in response.data]

        elif self.provider == "huggingface":
            vectors = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return vectors.tolist()

        elif self.provider == "ollama":
            import requests
            embeddings = []
            for text in texts:
                resp = requests.post(
                    "http://localhost:11434/api/embeddings",
                    json={"model": self.model_name, "prompt": text},
                    timeout=30,
                )
                resp.raise_for_status()
                embeddings.append(resp.json()["embedding"])
            return embeddings

        raise ValueError(f"Provider not supported: {self.provider}")

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        if hasattr(self, "embedding_dim"):
            return self.embedding_dim
        _dims = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "nomic-embed-text": 768,
        }
        return _dims.get(self.model_name, 384)
