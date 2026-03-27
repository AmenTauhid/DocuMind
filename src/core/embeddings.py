"""Embedding model setup — local sentence-transformers, no API key needed."""

from langchain_community.embeddings import SentenceTransformerEmbeddings

from src.config import settings

_embedding_instance: SentenceTransformerEmbeddings | None = None


def get_embedding_function() -> SentenceTransformerEmbeddings:
    """Return a cached SentenceTransformer embedding function."""
    global _embedding_instance
    if _embedding_instance is None:
        _embedding_instance = SentenceTransformerEmbeddings(
            model_name=settings.embedding_model,
        )
    return _embedding_instance
