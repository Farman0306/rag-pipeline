"""
Text Preprocessor Module
Cleans and normalizes text before embedding.
"""

import re
import logging
from typing import List
from src.ingestion.document_loader import Document

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Cleans and normalizes raw text extracted from documents.

    Operations:
        - Remove excessive whitespace and newlines
        - Strip special characters
        - Normalize unicode
        - Remove boilerplate headers/footers (optional)

    Example:
        preprocessor = TextPreprocessor(remove_urls=True, lowercase=False)
        clean_docs = preprocessor.process(docs)
    """

    def __init__(
        self,
        remove_urls: bool = False,
        remove_emails: bool = False,
        remove_numbers: bool = False,
        lowercase: bool = False,
        min_chunk_length: int = 30,
    ):
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_numbers = remove_numbers
        self.lowercase = lowercase
        self.min_chunk_length = min_chunk_length

    def process(self, documents: List[Document]) -> List[Document]:
        """
        Apply all configured preprocessing steps to a list of documents.

        Args:
            documents: List of Document objects.

        Returns:
            Cleaned list of Document objects. Short documents are filtered out.
        """
        processed = []
        for doc in documents:
            cleaned = self._clean(doc.page_content)
            if len(cleaned) >= self.min_chunk_length:
                processed.append(Document(
                    page_content=cleaned,
                    metadata={**doc.metadata, "preprocessed": True}
                ))
        removed = len(documents) - len(processed)
        if removed > 0:
            logger.info(f"Removed {removed} documents shorter than {self.min_chunk_length} chars")
        return processed

    def _clean(self, text: str) -> str:
        # Normalize unicode
        import unicodedata
        text = unicodedata.normalize("NFKC", text)

        # Remove URLs
        if self.remove_urls:
            text = re.sub(r"https?://\S+|www\.\S+", "", text)

        # Remove emails
        if self.remove_emails:
            text = re.sub(r"\S+@\S+\.\S+", "", text)

        # Remove numbers
        if self.remove_numbers:
            text = re.sub(r"\b\d+\b", "", text)

        # Remove excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\s*\|\s*", " | ", text)

        if self.lowercase:
            text = text.lower()

        return text.strip()
