"""
Document Loader Module
Supports loading from PDF, DOCX, TXT, CSV, HTML, and URLs.
"""

import os
import logging
from pathlib import Path
from typing import List, Optional, Union
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a loaded document with content and metadata."""
    page_content: str
    metadata: dict = field(default_factory=dict)

    def __repr__(self):
        return f"Document(source={self.metadata.get('source', 'unknown')}, chars={len(self.page_content)})"


class DocumentLoader:
    """
    Multi-format document loader supporting PDF, DOCX, TXT, CSV, HTML, and web URLs.

    Example:
        loader = DocumentLoader()
        docs = loader.load("./data/raw/report.pdf")
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv", ".html", ".md"}

    def __init__(self):
        self._loaders = {
            ".pdf": self._load_pdf,
            ".txt": self._load_text,
            ".md": self._load_text,
            ".docx": self._load_docx,
            ".csv": self._load_csv,
            ".html": self._load_html,
        }

    def load(self, source: Union[str, Path]) -> List[Document]:
        """
        Load documents from a file path or URL.

        Args:
            source: File path or URL string.

        Returns:
            List of Document objects.
        """
        source = str(source)

        if source.startswith("http://") or source.startswith("https://"):
            return self._load_url(source)

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Source not found: {source}")

        if path.is_dir():
            return self._load_directory(path)

        ext = path.suffix.lower()
        if ext not in self._loaders:
            raise ValueError(f"Unsupported file type: {ext}. Supported: {self.SUPPORTED_EXTENSIONS}")

        logger.info(f"Loading document from: {source}")
        return self._loaders[ext](path)

    def _load_directory(self, directory: Path) -> List[Document]:
        docs = []
        for file_path in directory.rglob("*"):
            if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    docs.extend(self.load(file_path))
                except Exception as e:
                    logger.warning(f"Failed to load {file_path}: {e}")
        logger.info(f"Loaded {len(docs)} documents from directory: {directory}")
        return docs

    def _load_pdf(self, path: Path) -> List[Document]:
        try:
            import pypdf
            docs = []
            with open(path, "rb") as f:
                reader = pypdf.PdfReader(f)
                for i, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    if text.strip():
                        docs.append(Document(
                            page_content=text,
                            metadata={"source": str(path), "page": i + 1, "total_pages": len(reader.pages), "type": "pdf"}
                        ))
            logger.info(f"Loaded {len(docs)} pages from PDF: {path.name}")
            return docs
        except ImportError:
            raise ImportError("pypdf is required for PDF loading. Run: pip install pypdf")

    def _load_text(self, path: Path) -> List[Document]:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        return [Document(
            page_content=content,
            metadata={"source": str(path), "type": path.suffix.lstrip(".")}
        )]

    def _load_docx(self, path: Path) -> List[Document]:
        try:
            import docx
            doc = docx.Document(str(path))
            content = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            return [Document(
                page_content=content,
                metadata={"source": str(path), "type": "docx"}
            )]
        except ImportError:
            raise ImportError("python-docx is required. Run: pip install python-docx")

    def _load_csv(self, path: Path) -> List[Document]:
        import csv
        docs = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                content = " | ".join([f"{k}: {v}" for k, v in row.items()])
                docs.append(Document(
                    page_content=content,
                    metadata={"source": str(path), "row": i + 1, "type": "csv"}
                ))
        return docs

    def _load_html(self, path: Path) -> List[Document]:
        try:
            from bs4 import BeautifulSoup
            with open(path, "r", encoding="utf-8") as f:
                soup = BeautifulSoup(f.read(), "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            return [Document(page_content=text, metadata={"source": str(path), "type": "html"})]
        except ImportError:
            raise ImportError("beautifulsoup4 is required. Run: pip install beautifulsoup4")

    def _load_url(self, url: str) -> List[Document]:
        try:
            import requests
            from bs4 import BeautifulSoup
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            return [Document(page_content=text, metadata={"source": url, "type": "url"})]
        except ImportError:
            raise ImportError("requests and beautifulsoup4 are required. Run: pip install requests beautifulsoup4")
