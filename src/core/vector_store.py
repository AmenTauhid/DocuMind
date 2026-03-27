"""ChromaDB vector store — Repository Pattern wrapper."""

import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import settings
from src.core.embeddings import get_embedding_function
from src.models.schemas import DocumentInfo

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages all ChromaDB operations: add, search, delete, stats."""

    def __init__(
        self,
        collection_name: str = "documind",
        persist_directory: str | None = None,
    ) -> None:
        """Initialize the ChromaDB-backed vector store.

        Args:
            collection_name: Name of the ChromaDB collection.
            persist_directory: Path for on-disk persistence. Defaults to config value.
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory or settings.chroma_persist_dir

        # Ensure the persist directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        self._embedding_function = get_embedding_function()
        self._store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self._embedding_function,
            persist_directory=self.persist_directory,
        )

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Add chunked documents to ChromaDB.

        Returns:
            List of document IDs assigned by ChromaDB.
        """
        if not documents:
            return []
        ids = self._store.add_documents(documents)
        logger.info("Added %d documents to collection '%s'", len(ids), self.collection_name)
        return ids

    def search(
        self,
        query: str,
        k: int | None = None,
        filter_metadata: dict | None = None,
    ) -> list[dict]:
        """Semantic similarity search.

        Args:
            query: The search query string.
            k: Number of results to return. Defaults to config RETRIEVAL_TOP_K.
            filter_metadata: Optional ChromaDB metadata filter.

        Returns:
            List of dicts with keys: content, metadata, score.
        """
        k = k or settings.retrieval_top_k

        kwargs: dict = {"k": k}
        if filter_metadata:
            kwargs["filter"] = filter_metadata

        results = self._store.similarity_search_with_relevance_scores(query, **kwargs)

        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": score,
            }
            for doc, score in results
        ]

    def delete_collection(self, collection_name: str | None = None) -> None:
        """Delete an entire collection from ChromaDB."""
        name = collection_name or self.collection_name
        try:
            self._store._client.delete_collection(name)
            logger.info("Deleted collection '%s'", name)
            # Re-create the store pointing to the default collection
            if name == self.collection_name:
                self._store = Chroma(
                    collection_name=self.collection_name,
                    embedding_function=self._embedding_function,
                    persist_directory=self.persist_directory,
                )
        except Exception as exc:
            logger.error("Failed to delete collection '%s': %s", name, exc)
            raise

    def get_stats(self) -> dict:
        """Return collection statistics."""
        collection = self._store._collection
        count = collection.count()
        return {
            "collection_name": self.collection_name,
            "total_chunks": count,
        }

    def list_documents(self) -> list[DocumentInfo]:
        """Get unique documents (by source) with metadata."""
        collection = self._store._collection
        count = collection.count()

        if count == 0:
            return []

        # Fetch all metadata to aggregate by source
        all_data = collection.get(include=["metadatas"])
        metadatas = all_data.get("metadatas", [])

        # Group by source file
        source_map: dict[str, dict] = {}
        for meta in metadatas:
            source = meta.get("source", "unknown")
            if source not in source_map:
                source_map[source] = {
                    "source": source,
                    "file_type": meta.get("file_type", "unknown"),
                    "num_chunks": 0,
                    "ingested_at": meta.get("ingestion_timestamp"),
                }
            source_map[source]["num_chunks"] += 1

        return [DocumentInfo(**info) for info in source_map.values()]
