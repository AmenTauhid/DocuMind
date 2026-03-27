"""Tests for agent intent classification and routing."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.researcher import ResearcherAgent


class TestResearcher:
    """Test the research agent."""

    @pytest.mark.asyncio
    async def test_returns_answer_with_sources(
        self, mock_llm: MagicMock, mock_vector_store: MagicMock
    ) -> None:
        """Researcher should return an answer and source citations."""
        agent = ResearcherAgent(mock_llm, mock_vector_store)
        result = await agent.research("What is the PTO policy?")

        assert result.answer == "This is a mock LLM response."
        assert len(result.sources) == 2
        assert result.sources[0].file == "company_policy.md"
        assert result.sources[0].relevance_score > 0
        mock_llm.ainvoke.assert_called_once()

    @pytest.mark.asyncio
    async def test_handles_no_results(self, mock_llm: MagicMock) -> None:
        """Researcher should return a helpful message when no documents exist."""
        empty_store = MagicMock()
        empty_store.search.return_value = []

        agent = ResearcherAgent(mock_llm, empty_store)
        result = await agent.research("Anything?")

        assert "upload documents" in result.answer.lower() or "don't have" in result.answer.lower()
        assert result.sources == []
        mock_llm.ainvoke.assert_not_called()


class TestIntentClassification:
    """Test that the supervisor classifies intents correctly."""

    @pytest.mark.asyncio
    async def test_question_intent(self) -> None:
        """Supervisor should classify a question intent."""
        from src.agents.supervisor import SupervisorAgent

        mock_llm = MagicMock()
        response = MagicMock()
        response.content = "question"
        mock_llm.ainvoke = AsyncMock(return_value=response)

        mock_store = MagicMock()
        mock_store.search.return_value = [
            {
                "content": "test content",
                "metadata": {"source": "test.md", "page_number": 1, "chunk_index": 0},
                "score": 0.9,
            }
        ]
        mock_store.add_documents.return_value = []
        mock_store.get_stats.return_value = {"collection_name": "test", "total_chunks": 0}

        supervisor = SupervisorAgent(mock_llm, mock_store)
        result = await supervisor.run("What is the PTO policy?", mode="auto")

        assert "researcher" in result.agent_trace

    @pytest.mark.asyncio
    async def test_forced_extract_mode(self) -> None:
        """When mode='extract', supervisor should route to extractor."""
        from src.agents.supervisor import SupervisorAgent

        mock_llm = MagicMock()
        response = MagicMock()
        response.content = '{"deadlines": []}'
        mock_llm.ainvoke = AsyncMock(return_value=response)

        mock_store = MagicMock()
        mock_store.search.return_value = [
            {
                "content": "Deadline: March 15 for Q1 report",
                "metadata": {"source": "report.md", "page_number": 1, "chunk_index": 0},
                "score": 0.8,
            }
        ]
        mock_store.add_documents.return_value = []
        mock_store.get_stats.return_value = {"collection_name": "test", "total_chunks": 0}

        supervisor = SupervisorAgent(mock_llm, mock_store)
        result = await supervisor.run("Extract all deadlines", mode="extract")

        assert "extractor" in result.agent_trace
