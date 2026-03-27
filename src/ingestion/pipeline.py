"""ETL pipeline: parse -> preprocess -> chunk -> embed -> store."""

import logging
import time
import uuid

from langchain_core.documents import Document

from src.ingestion.chunker import chunk_documents
from src.ingestion.parsers import get_parser
from src.ingestion.preprocessor import preprocess
from src.models.schemas import IngestionResult

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Orchestrates document ingestion from file to vector store."""

    def __init__(self, vector_store: "VectorStoreManager") -> None:  # noqa: F821
        """Initialize with a VectorStoreManager instance."""
        self.vector_store = vector_store

    def ingest_file(self, file_path: str, filename: str) -> IngestionResult:
        """Ingest a single file: parse -> preprocess -> chunk -> store.

        Returns an IngestionResult with stats or error info.
        """
        start = time.time()
        document_id = uuid.uuid4().hex

        try:
            # Parse
            parser = get_parser(file_path)
            documents: list[Document] = parser.parse(file_path)

            if not documents:
                return IngestionResult(
                    document_id=document_id,
                    filename=filename,
                    num_chunks=0,
                    processing_time_seconds=time.time() - start,
                    status="error",
                    error="No content extracted from file.",
                )

            # Preprocess
            for doc in documents:
                doc.page_content = preprocess(doc.page_content)

            # Filter out empty documents after preprocessing
            documents = [doc for doc in documents if doc.page_content.strip()]

            # Chunk
            chunks = chunk_documents(documents)

            # Add ingestion metadata
            for chunk in chunks:
                chunk.metadata["document_id"] = document_id
                chunk.metadata["ingestion_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")

            # Store in vector database
            self.vector_store.add_documents(chunks)

            elapsed = time.time() - start
            logger.info(
                "Ingested %s: %d chunks in %.2fs",
                filename,
                len(chunks),
                elapsed,
            )

            return IngestionResult(
                document_id=document_id,
                filename=filename,
                num_chunks=len(chunks),
                processing_time_seconds=elapsed,
                status="success",
            )

        except Exception as exc:
            elapsed = time.time() - start
            logger.error("Failed to ingest %s: %s", filename, exc)
            return IngestionResult(
                document_id=document_id,
                filename=filename,
                num_chunks=0,
                processing_time_seconds=elapsed,
                status="error",
                error=str(exc),
            )

    def ingest_batch(
        self, file_paths: list[tuple[str, str]]
    ) -> list[IngestionResult]:
        """Ingest multiple files. Errors per-file don't fail the batch.

        Args:
            file_paths: List of (file_path, filename) tuples.

        Returns:
            List of IngestionResult, one per file.
        """
        results: list[IngestionResult] = []
        for file_path, filename in file_paths:
            result = self.ingest_file(file_path, filename)
            results.append(result)
        return results
