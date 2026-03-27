"""Research Agent — RAG-based question answering with citations."""

import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.core.prompts import RESEARCHER_PROMPT
from src.core.vector_store import VectorStoreManager
from src.models.schemas import SourceCitation

logger = logging.getLogger(__name__)


class ResearchResult:
    """Container for research agent output."""

    def __init__(
        self,
        answer: str,
        sources: list[SourceCitation],
        context_documents: list[dict],
    ) -> None:
        self.answer = answer
        self.sources = sources
        self.context_documents = context_documents


class ResearcherAgent:
    """Retrieves relevant document chunks and synthesizes an answer with citations."""

    def __init__(self, llm: ChatAnthropic, vector_store: VectorStoreManager) -> None:
        """Initialize with an LLM client and vector store."""
        self.llm = llm
        self.vector_store = vector_store

    async def research(self, query: str, k: int | None = None) -> ResearchResult:
        """Run the RAG pipeline: retrieve -> augment prompt -> generate answer.

        Args:
            query: The user's question.
            k: Number of chunks to retrieve.

        Returns:
            ResearchResult with answer, citations, and raw context.
        """
        # Retrieve relevant chunks
        results = self.vector_store.search(query, k=k)

        if not results:
            return ResearchResult(
                answer="I don't have any documents to answer this question. Please upload documents first.",
                sources=[],
                context_documents=[],
            )

        # Build context string with source attributions
        context_parts: list[str] = []
        sources: list[SourceCitation] = []

        for i, result in enumerate(results):
            meta = result["metadata"]
            source_label = f"[Source: {meta.get('source', 'unknown')}, Page {meta.get('page_number', 'N/A')}]"
            context_parts.append(f"--- Chunk {i + 1} {source_label} ---\n{result['content']}")

            sources.append(
                SourceCitation(
                    file=meta.get("source", "unknown"),
                    page=meta.get("page_number"),
                    chunk_index=meta.get("chunk_index", 0),
                    relevance_score=round(result.get("score", 0.0), 4),
                )
            )

        context = "\n\n".join(context_parts)

        # Generate answer
        messages = [
            SystemMessage(content=RESEARCHER_PROMPT),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
        ]

        response = await self.llm.ainvoke(messages)
        answer = response.content if isinstance(response.content, str) else str(response.content)

        logger.info("Research agent answered query with %d sources", len(sources))

        return ResearchResult(
            answer=answer,
            sources=sources,
            context_documents=results,
        )
