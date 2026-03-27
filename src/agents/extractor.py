"""Extraction Agent — pulls structured JSON data from document context."""

import json
import logging
import re

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.core.prompts import EXTRACTOR_PROMPT
from src.core.vector_store import VectorStoreManager
from src.models.schemas import ExtractionResult, SourceCitation

logger = logging.getLogger(__name__)


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences (```json ... ```) from LLM output."""
    text = re.sub(r"^```(?:json)?\s*\n?", "", text.strip())
    text = re.sub(r"\n?```\s*$", "", text.strip())
    return text.strip()


class ExtractorAgent:
    """Extracts structured data from documents based on a user query."""

    def __init__(self, llm: ChatAnthropic, vector_store: VectorStoreManager) -> None:
        """Initialize with an LLM client and vector store."""
        self.llm = llm
        self.vector_store = vector_store

    async def extract(
        self,
        query: str,
        context_documents: list[dict] | None = None,
    ) -> ExtractionResult:
        """Extract structured data from documents.

        Args:
            query: What to extract (e.g., "Extract all deadlines").
            context_documents: Pre-retrieved chunks. If None, performs its own retrieval.

        Returns:
            ExtractionResult with parsed JSON data and sources.
        """
        # Retrieve context if not provided
        if context_documents is None:
            context_documents = self.vector_store.search(query)

        if not context_documents:
            return ExtractionResult(
                extracted_data={},
                sources=[],
                raw_response="No documents available for extraction.",
            )

        # Build context
        context_parts: list[str] = []
        sources: list[SourceCitation] = []

        for i, result in enumerate(context_documents):
            meta = result["metadata"]
            context_parts.append(
                f"--- Document {i + 1} (source: {meta.get('source', 'unknown')}) ---\n"
                f"{result['content']}"
            )
            sources.append(
                SourceCitation(
                    file=meta.get("source", "unknown"),
                    page=meta.get("page_number"),
                    chunk_index=meta.get("chunk_index", 0),
                    relevance_score=round(result.get("score", 0.0), 4),
                )
            )

        context = "\n\n".join(context_parts)

        messages = [
            SystemMessage(content=EXTRACTOR_PROMPT),
            HumanMessage(content=f"Context:\n{context}\n\nExtraction request: {query}"),
        ]

        response = await self.llm.ainvoke(messages)
        raw = response.content if isinstance(response.content, str) else str(response.content)

        # Parse JSON from response
        cleaned = _strip_code_fences(raw)
        try:
            extracted_data = json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("Extractor returned invalid JSON, wrapping raw response")
            extracted_data = {"raw_text": cleaned}

        logger.info("Extractor agent completed extraction from %d sources", len(sources))

        return ExtractionResult(
            extracted_data=extracted_data,
            sources=sources,
            raw_response=raw,
        )
