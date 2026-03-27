"""Tests for the ingestion pipeline: parsers, preprocessor, and chunker."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.ingestion.chunker import chunk_documents
from src.ingestion.parsers import (
    MarkdownParser,
    TextParser,
    get_parser,
)
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.preprocessor import preprocess


# --- Parser tests ---


class TestParsers:
    """Test document parsers for each supported file type."""

    def test_text_parser_returns_documents(self, sample_text_file: Path) -> None:
        """TextParser should return at least one document with correct metadata."""
        parser = TextParser()
        docs = parser.parse(str(sample_text_file))
        assert len(docs) == 1
        assert "sample document" in docs[0].page_content
        assert docs[0].metadata["file_type"] == "txt"
        assert docs[0].metadata["source"] == "sample.txt"

    def test_markdown_parser_returns_documents(self, sample_markdown_file: Path) -> None:
        """MarkdownParser should return a document with correct metadata."""
        parser = MarkdownParser()
        docs = parser.parse(str(sample_markdown_file))
        assert len(docs) == 1
        assert "# Test Document" in docs[0].page_content
        assert docs[0].metadata["file_type"] == "md"

    def test_get_parser_selects_correct_parser(self) -> None:
        """get_parser should return the right parser for each extension."""
        assert type(get_parser("test.txt")).__name__ == "TextParser"
        assert type(get_parser("test.md")).__name__ == "MarkdownParser"
        assert type(get_parser("test.pdf")).__name__ == "PDFParser"
        assert type(get_parser("test.docx")).__name__ == "DocxParser"

    def test_unsupported_extension_raises(self) -> None:
        """get_parser should raise ValueError for unsupported extensions."""
        with pytest.raises(ValueError, match="Unsupported file type"):
            get_parser("test.xyz")

    def test_empty_file_returns_empty_list(self, tmp_path: Path) -> None:
        """Parser should return empty list for empty files."""
        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("")
        parser = TextParser()
        docs = parser.parse(str(empty_file))
        assert docs == []


# --- Preprocessor tests ---


class TestPreprocessor:
    """Test text preprocessing and normalization."""

    def test_whitespace_normalization(self) -> None:
        """Multiple spaces should be collapsed to one."""
        result = preprocess("hello    world")
        assert result == "hello world"

    def test_unicode_normalization(self) -> None:
        """Unicode characters should be normalized (NFKC)."""
        result = preprocess("\ufb01nance")  # fi ligature
        assert "fi" in result

    def test_excessive_newlines_stripped(self) -> None:
        """3+ consecutive newlines should be reduced to 2."""
        result = preprocess("paragraph 1\n\n\n\n\nparagraph 2")
        assert "\n\n\n" not in result
        assert "paragraph 1" in result
        assert "paragraph 2" in result

    def test_page_number_removal(self) -> None:
        """Common page headers/footers should be removed."""
        result = preprocess("Some content\nPage 3 of 10\nMore content")
        assert "Page 3 of 10" not in result
        assert "Some content" in result

    def test_strip_leading_trailing(self) -> None:
        """Leading/trailing whitespace should be stripped."""
        result = preprocess("  \n  hello  \n  ")
        assert result == "hello"


# --- Chunker tests ---


class TestChunker:
    """Test document chunking."""

    def test_chunks_have_metadata(self, sample_markdown_file: Path) -> None:
        """Each chunk should have chunk_index in metadata."""
        parser = MarkdownParser()
        docs = parser.parse(str(sample_markdown_file))
        chunks = chunk_documents(docs, chunk_size=50, chunk_overlap=10)

        assert len(chunks) > 0
        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i
            assert "source" in chunk.metadata

    def test_chunk_size_respected(self, sample_markdown_file: Path) -> None:
        """Chunks should not exceed the configured chunk_size by much."""
        parser = MarkdownParser()
        docs = parser.parse(str(sample_markdown_file))
        chunk_size = 100
        chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=10)

        for chunk in chunks:
            # Allow some tolerance as RecursiveCharacterTextSplitter isn't exact
            assert len(chunk.page_content) <= chunk_size * 1.5


# --- Pipeline tests ---


class TestPipeline:
    """Test the ingestion pipeline orchestration."""

    def test_ingest_file_returns_success(
        self, sample_markdown_file: Path, mock_vector_store: MagicMock
    ) -> None:
        """Successful ingestion should return status='success' with chunk count."""
        pipeline = IngestionPipeline(mock_vector_store)
        result = pipeline.ingest_file(str(sample_markdown_file), "sample.md")

        assert result.status == "success"
        assert result.num_chunks > 0
        assert result.filename == "sample.md"
        assert result.processing_time_seconds >= 0
        mock_vector_store.add_documents.assert_called_once()

    def test_ingest_unsupported_file_returns_error(
        self, tmp_path: Path, mock_vector_store: MagicMock
    ) -> None:
        """Ingesting an unsupported file type should return status='error'."""
        bad_file = tmp_path / "test.xyz"
        bad_file.write_text("content")
        pipeline = IngestionPipeline(mock_vector_store)
        result = pipeline.ingest_file(str(bad_file), "test.xyz")

        assert result.status == "error"
        assert "Unsupported" in (result.error or "")

    def test_batch_continues_on_error(
        self, sample_markdown_file: Path, tmp_path: Path, mock_vector_store: MagicMock
    ) -> None:
        """Batch ingestion should continue processing even if one file fails."""
        bad_file = tmp_path / "bad.xyz"
        bad_file.write_text("content")

        pipeline = IngestionPipeline(mock_vector_store)
        results = pipeline.ingest_batch([
            (str(bad_file), "bad.xyz"),
            (str(sample_markdown_file), "sample.md"),
        ])

        assert len(results) == 2
        assert results[0].status == "error"
        assert results[1].status == "success"
