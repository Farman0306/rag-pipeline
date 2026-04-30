"""
Vector Store Module
Supports Qdrant, ChromaDB, and an in-memory FAISS store.
"""

import logging
import uuid
from typing import List, Optional, Dict, Any, Tuple
from src.ingestion.document_loader import Document

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Unified vector store interface.

    Backends:
        - qdrant:  Qdrant (local or cloud)
        - chroma:  ChromaDB (local persistent)
        - faiss:   In-memory FAISS (no persistence)

    Example:
        store = VectorStore(backend="chroma", collection_name="my_docs")
        store.add_documents(docs, embeddings)
        results = store.similarity_search(query_embedding, top_k=5)
    """

    def __init__(
        self,
        backend: str = "chroma",
        collection_name: str = "rag_collection",
        embedding_dim: int = 384,
        persist_dir: str = "./data/vectorstore",
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
    ):
        self.backend = backend.lower()
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.persist_dir = persist_dir
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self._client = None
        self._collection = None

        self._init_backend()

    def _init_backend(self):
        if self.backend == "chroma":
            self._init_chroma()
        elif self.backend == "qdrant":
            self._init_qdrant()
        elif self.backend == "faiss":
            self._init_faiss()
        else:
            raise ValueError(f"Unknown backend: {self.backend}. Choose: chroma, qdrant, faiss")

    def _init_chroma(self):
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"ChromaDB initialized. Collection: {self.collection_name} | Path: {self.persist_dir}")
        except ImportError:
            raise ImportError("chromadb required. Run: pip install chromadb")

    def _init_qdrant(self):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            if self.qdrant_url:
                self._client = QdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)
            else:
                self._client = QdrantClient(path=self.persist_dir)

            existing = [c.name for c in self._client.get_collections().collections]
            if self.collection_name not in existing:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE),
                )
            logger.info(f"Qdrant initialized. Collection: {self.collection_name}")
        except ImportError:
            raise ImportError("qdrant-client required. Run: pip install qdrant-client")

    def _init_faiss(self):
        try:
            import faiss
            import numpy as np
            self._index = faiss.IndexFlatIP(self.embedding_dim)
            self._documents: List[Document] = []
            logger.info(f"FAISS in-memory index initialized (dim={self.embedding_dim})")
        except ImportError:
            raise ImportError("faiss-cpu required. Run: pip install faiss-cpu")

    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> List[str]:
        """
        Add documents with their pre-computed embeddings to the vector store.

        Args:
            documents:  List of Document objects.
            embeddings: Corresponding embedding vectors.

        Returns:
            List of assigned document IDs.
        """
        if len(documents) != len(embeddings):
            raise ValueError("documents and embeddings must have the same length.")

        ids = [str(uuid.uuid4()) for _ in documents]

        if self.backend == "chroma":
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=[d.page_content for d in documents],
                metadatas=[d.metadata for d in documents],
            )

        elif self.backend == "qdrant":
            from qdrant_client.models import PointStruct
            points = [
                PointStruct(id=i, vector=emb, payload={**doc.metadata, "content": doc.page_content})
                for i, (doc, emb) in enumerate(zip(documents, embeddings))
            ]
            self._client.upsert(collection_name=self.collection_name, points=points)

        elif self.backend == "faiss":
            import numpy as np
            vectors = np.array(embeddings, dtype="float32")
            faiss_norm = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / (faiss_norm + 1e-10)
            self._index.add(vectors)
            self._documents.extend(documents)

        logger.info(f"Added {len(documents)} documents to {self.backend}/{self.collection_name}")
        return ids

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve top-k similar documents.

        Args:
            query_embedding: Query vector.
            top_k:           Number of results to return.
            score_threshold: Minimum similarity score to include.
            filters:         Metadata filters (backend-dependent).

        Returns:
            List of (Document, score) tuples sorted by relevance.
        """
        if self.backend == "chroma":
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filters,
                include=["documents", "metadatas", "distances"],
            )
            output = []
            for content, meta, dist in zip(
                results["documents"][0], results["metadatas"][0], results["distances"][0]
            ):
                score = 1 - dist  # Convert cosine distance to similarity
                if score_threshold is None or score >= score_threshold:
                    output.append((Document(page_content=content, metadata=meta), score))
            return output

        elif self.backend == "qdrant":
            hits = self._client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                score_threshold=score_threshold,
            )
            return [
                (Document(page_content=h.payload.pop("content", ""), metadata=h.payload), h.score)
                for h in hits
            ]

        elif self.backend == "faiss":
            import numpy as np
            vec = np.array([query_embedding], dtype="float32")
            vec = vec / (np.linalg.norm(vec) + 1e-10)
            scores, indices = self._index.search(vec, top_k)
            output = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self._documents):
                    if score_threshold is None or score >= score_threshold:
                        output.append((self._documents[idx], float(score)))
            return output

        return []

    def delete_collection(self):
        """Delete the entire collection."""
        if self.backend == "chroma":
            self._client.delete_collection(self.collection_name)
        elif self.backend == "qdrant":
            self._client.delete_collection(self.collection_name)
        elif self.backend == "faiss":
            import faiss
            self._index = faiss.IndexFlatIP(self.embedding_dim)
            self._documents = []
        logger.warning(f"Deleted collection: {self.collection_name}")

    def count(self) -> int:
        """Return number of stored vectors."""
        if self.backend == "chroma":
            return self._collection.count()
        elif self.backend == "qdrant":
            return self._client.get_collection(self.collection_name).vectors_count
        elif self.backend == "faiss":
            return self._index.ntotal
        return 0
