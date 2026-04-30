"""Tests for ingestion modules."""

import pytest
from pathlib import Path
from src.ingestion.document_loader import DocumentLoader, Document
from src.ingestion.text_splitter import TextSplitter
from src.ingestion.preprocessor import TextPreprocessor


# ── DocumentLoader ─────────────────────────────────────────────

class TestDocumentLoader:

    def test_load_txt_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("Hello, this is a test document.\nIt has two lines.")
        loader = DocumentLoader()
        docs = loader.load(str(f))
        assert len(docs) == 1
        assert "Hello" in docs[0].page_content
        assert docs[0].metadata["source"] == str(f)
        assert docs[0].metadata["type"] == "txt"

    def test_load_markdown_file(self, tmp_path):
        f = tmp_path / "readme.md"
        f.write_text("# Title\n\nSome markdown content here.")
        loader = DocumentLoader()
        docs = loader.load(str(f))
        assert len(docs) == 1
        assert "Title" in docs[0].page_content

    def test_load_directory(self, tmp_path):
        (tmp_path / "doc1.txt").write_text("Document one content.")
        (tmp_path / "doc2.txt").write_text("Document two content.")
        (tmp_path / "ignore.xyz").write_text("Should be ignored.")
        loader = DocumentLoader()
        docs = loader.load(str(tmp_path))
        assert len(docs) == 2

    def test_load_nonexistent_raises(self):
        loader = DocumentLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/path/file.txt")

    def test_unsupported_extension_raises(self, tmp_path):
        f = tmp_path / "data.xyz"
        f.write_text("content")
        loader = DocumentLoader()
        with pytest.raises(ValueError, match="Unsupported file type"):
            loader.load(str(f))

    def test_document_repr(self):
        doc = Document(page_content="test content", metadata={"source": "file.txt"})
        assert "file.txt" in repr(doc)
        assert "11" in repr(doc)  # len("test content")


# ── TextSplitter ───────────────────────────────────────────────

class TestTextSplitter:

    def test_recursive_split_long_text(self):
        text = "word " * 500   # ~2500 chars
        doc = Document(page_content=text, metadata={"source": "test.txt"})
        splitter = TextSplitter(chunk_size=200, chunk_overlap=20, strategy="recursive")
        chunks = splitter.split_documents([doc])
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.page_content) <= 220  # allow slight overflow at word boundary

    def test_sentence_split_preserves_sentences(self):
        text = "This is sentence one. This is sentence two. And here is three."
        doc = Document(page_content=text, metadata={"source": "test.txt"})
        splitter = TextSplitter(chunk_size=1000, chunk_overlap=0, strategy="sentence")
        chunks = splitter.split_documents([doc])
        assert len(chunks) == 1
        assert "sentence one" in chunks[0].page_content

    def test_chunk_metadata_preserved(self):
        doc = Document(page_content="a " * 300, metadata={"source": "test.txt", "page": 1})
        splitter = TextSplitter(chunk_size=100, chunk_overlap=10)
        chunks = splitter.split_documents([doc])
        for chunk in chunks:
            assert chunk.metadata["source"] == "test.txt"
            assert chunk.metadata["page"] == 1
            assert "chunk_index" in chunk.metadata

    def test_empty_document_filtered(self):
        doc = Document(page_content="   \n  ", metadata={"source": "test.txt"})
        splitter = TextSplitter(chunk_size=512)
        chunks = splitter.split_documents([doc])
        assert len(chunks) == 0

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            TextSplitter(strategy="unknown")

    def test_token_split(self):
        text = "token " * 400
        doc = Document(page_content=text, metadata={})
        splitter = TextSplitter(chunk_size=100, chunk_overlap=10, strategy="token")
        chunks = splitter.split_documents([doc])
        assert len(chunks) > 1


# ── TextPreprocessor ───────────────────────────────────────────

class TestTextPreprocessor:

    def test_removes_extra_whitespace(self):
        doc = Document(page_content="Hello    world\n\n\n\nend", metadata={})
        pp = TextPreprocessor()
        result = pp.process([doc])
        assert "    " not in result[0].page_content
        assert "\n\n\n" not in result[0].page_content

    def test_removes_urls(self):
        doc = Document(page_content="Visit https://example.com for more info.", metadata={})
        pp = TextPreprocessor(remove_urls=True)
        result = pp.process([doc])
        assert "https://" not in result[0].page_content

    def test_filters_short_documents(self):
        short = Document(page_content="Hi", metadata={})
        long = Document(page_content="This is a much longer document content.", metadata={})
        pp = TextPreprocessor(min_chunk_length=10)
        result = pp.process([short, long])
        assert len(result) == 1

    def test_lowercase(self):
        doc = Document(page_content="Hello WORLD", metadata={})
        pp = TextPreprocessor(lowercase=True)
        result = pp.process([doc])
        assert result[0].page_content == "hello world"

    def test_preprocessed_flag_added(self):
        doc = Document(page_content="Valid content here to process.", metadata={})
        pp = TextPreprocessor()
        result = pp.process([doc])
        assert result[0].metadata.get("preprocessed") is True
