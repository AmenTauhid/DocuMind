"""Document parsers — Strategy Pattern for file-type-specific extraction."""

import logging
from abc import ABC, abstractmethod
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentParser(ABC):
    """Base class for all document parsers."""

    @abstractmethod
    def parse(self, file_path: str) -> list[Document]:
        """Parse a file and return a list of LangChain Documents with metadata."""
        ...


class PDFParser(DocumentParser):
    """Extract text from PDF files using PyPDF2."""

    def parse(self, file_path: str) -> list[Document]:
        """Parse a PDF file, returning one Document per page."""
        from PyPDF2 import PdfReader

        reader = PdfReader(file_path)
        documents: list[Document] = []
        filename = Path(file_path).name

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if not text.strip():
                logger.warning("Page %d of %s yielded empty text", i + 1, filename)
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page_number": i + 1,
                        "file_type": "pdf",
                        "title": Path(file_path).stem,
                    },
                )
            )
        return documents


class DocxParser(DocumentParser):
    """Extract text from DOCX files using python-docx."""

    def parse(self, file_path: str) -> list[Document]:
        """Parse a DOCX file, returning a single Document with all paragraphs."""
        import docx

        doc = docx.Document(file_path)
        text = "\n".join(para.text for para in doc.paragraphs if para.text.strip())
        filename = Path(file_path).name

        if not text.strip():
            logger.warning("DOCX file %s yielded empty text", filename)
            return []

        return [
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page_number": 1,
                    "file_type": "docx",
                    "title": Path(file_path).stem,
                },
            )
        ]


class TextParser(DocumentParser):
    """Extract text from plain text files."""

    def parse(self, file_path: str) -> list[Document]:
        """Parse a TXT file, returning a single Document."""
        text = Path(file_path).read_text(encoding="utf-8")
        filename = Path(file_path).name

        if not text.strip():
            return []

        return [
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page_number": 1,
                    "file_type": "txt",
                    "title": Path(file_path).stem,
                },
            )
        ]


class MarkdownParser(DocumentParser):
    """Extract text from Markdown files."""

    def parse(self, file_path: str) -> list[Document]:
        """Parse a Markdown file, returning a single Document."""
        text = Path(file_path).read_text(encoding="utf-8")
        filename = Path(file_path).name

        if not text.strip():
            return []

        return [
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page_number": 1,
                    "file_type": "md",
                    "title": Path(file_path).stem,
                },
            )
        ]


# Strategy registry — maps file extension to parser class
PARSER_REGISTRY: dict[str, type[DocumentParser]] = {
    ".pdf": PDFParser,
    ".docx": DocxParser,
    ".txt": TextParser,
    ".md": MarkdownParser,
}


def get_parser(file_path: str) -> DocumentParser:
    """Select the appropriate parser based on file extension."""
    ext = Path(file_path).suffix.lower()
    parser_cls = PARSER_REGISTRY.get(ext)
    if parser_cls is None:
        raise ValueError(f"Unsupported file type: {ext}")
    return parser_cls()
