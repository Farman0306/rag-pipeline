"""
Text Splitter Module
Implements multiple chunking strategies: recursive character splitting,
sentence-aware splitting, and semantic chunking.
"""

import re
import logging
from typing import List, Optional
from src.ingestion.document_loader import Document

logger = logging.getLogger(__name__)


class TextSplitter:
    """
    Splits documents into smaller chunks for embedding.

    Supports:
        - Recursive Character Splitting
        - Sentence-aware Splitting
        - Token-based Splitting

    Example:
        splitter = TextSplitter(chunk_size=512, chunk_overlap=64)
        chunks = splitter.split_documents(docs)
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        strategy: str = "recursive",
        separators: Optional[List[str]] = None,
    ):
        """
        Args:
            chunk_size:    Maximum number of characters per chunk.
            chunk_overlap: Number of overlapping characters between chunks.
            strategy:      Splitting strategy — 'recursive', 'sentence', or 'token'.
            separators:    Custom list of separator strings for recursive splitting.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

        self._strategies = {
            "recursive": self._recursive_split,
            "sentence": self._sentence_split,
            "token": self._token_split,
        }

        if strategy not in self._strategies:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {list(self._strategies.keys())}")

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split a list of documents into chunks.

        Args:
            documents: List of Document objects to split.

        Returns:
            List of chunked Document objects with updated metadata.
        """
        all_chunks = []
        for doc in documents:
            chunks = self._strategies[self.strategy](doc.page_content)
            for i, chunk in enumerate(chunks):
                if chunk.strip():
                    all_chunks.append(Document(
                        page_content=chunk.strip(),
                        metadata={
                            **doc.metadata,
                            "chunk_index": i,
                            "total_chunks": len(chunks),
                            "chunk_size": len(chunk),
                        }
                    ))
        logger.info(f"Split {len(documents)} documents into {len(all_chunks)} chunks (strategy={self.strategy})")
        return all_chunks

    def _recursive_split(self, text: str) -> List[str]:
        """Recursively splits text using a priority list of separators."""
        chunks = []
        self._recursive_helper(text, self.separators, chunks)
        return chunks

    def _recursive_helper(self, text: str, separators: List[str], chunks: List[str]):
        if len(text) <= self.chunk_size:
            chunks.append(text)
            return

        sep = ""
        remaining_seps = []
        for i, s in enumerate(separators):
            if s in text:
                sep = s
                remaining_seps = separators[i + 1:]
                break

        if not sep:
            # Hard split as last resort
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunks.append(text[i:i + self.chunk_size])
            return

        splits = text.split(sep)
        current = ""
        for split in splits:
            candidate = (current + sep + split).strip() if current else split
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(split) > self.chunk_size:
                    self._recursive_helper(split, remaining_seps, chunks)
                else:
                    current = split
        if current:
            chunks.append(current)

    def _sentence_split(self, text: str) -> List[str]:
        """Splits text respecting sentence boundaries."""
        sentence_endings = re.compile(r'(?<=[.!?])\s+')
        sentences = sentence_endings.split(text)

        chunks = []
        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= self.chunk_size:
                current_chunk += (" " if current_chunk else "") + sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                    # Add overlap
                    overlap_text = current_chunk[-self.chunk_overlap:] if self.chunk_overlap else ""
                    current_chunk = overlap_text + " " + sentence if overlap_text else sentence
                else:
                    current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk)
        return chunks

    def _token_split(self, text: str) -> List[str]:
        """Splits based on approximate token count (1 token ≈ 4 chars)."""
        token_chunk_size = self.chunk_size * 4
        token_overlap = self.chunk_overlap * 4
        chunks = []
        for i in range(0, len(text), token_chunk_size - token_overlap):
            chunks.append(text[i:i + token_chunk_size])
        return chunks
