"""Shared test fixtures for DocuMind tests."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def sample_text_file(tmp_path: Path) -> Path:
    """Create a sample text file for testing."""
    file = tmp_path / "sample.txt"
    file.write_text("This is a sample document for testing purposes.\nIt has multiple lines.\n")
    return file


@pytest.fixture
def sample_markdown_file(tmp_path: Path) -> Path:
    """Create a sample markdown file for testing."""
    file = tmp_path / "sample.md"
    file.write_text(
        "# Test Document\n\n"
        "## Section 1\n\n"
        "This is the first section with some content about testing.\n\n"
        "## Section 2\n\n"
        "This is the second section with additional details.\n"
    )
    return file


@pytest.fixture
def mock_llm() -> MagicMock:
    """Create a mock ChatAnthropic that returns canned responses."""
    llm = MagicMock()
    response = MagicMock()
    response.content = "This is a mock LLM response."
    llm.ainvoke = AsyncMock(return_value=response)
    return llm


@pytest.fixture
def mock_vector_store() -> MagicMock:
    """Create a mock VectorStoreManager."""
    store = MagicMock()
    store.search.return_value = [
        {
            "content": "Sample chunk content about PTO policy.",
            "metadata": {
                "source": "company_policy.md",
                "page_number": 1,
                "chunk_index": 0,
                "file_type": "md",
            },
            "score": 0.85,
        },
        {
            "content": "Another chunk about employee benefits.",
            "metadata": {
                "source": "company_policy.md",
                "page_number": 1,
                "chunk_index": 1,
                "file_type": "md",
            },
            "score": 0.72,
        },
    ]
    store.add_documents.return_value = ["id1", "id2"]
    store.get_stats.return_value = {"collection_name": "documind", "total_chunks": 10}
    store.list_documents.return_value = []
    return store


@pytest.fixture
def test_client(mock_llm: MagicMock, mock_vector_store: MagicMock) -> TestClient:
    """Create a FastAPI TestClient with mocked dependencies."""
    from src.main import app

    # Override the lifespan by setting state directly
    app.state.llm = mock_llm
    app.state.vector_store = mock_vector_store

    # Mock supervisor
    supervisor = MagicMock()
    supervisor.researcher = MagicMock()
    supervisor.researcher.research = AsyncMock(
        return_value=MagicMock(
            answer="Mock answer",
            sources=[],
            context_documents=[],
        )
    )

    from src.models.schemas import QueryResponse
    supervisor.run = AsyncMock(
        return_value=QueryResponse(
            answer="Mock supervisor answer",
            sources=[],
            agent_trace=["researcher"],
            processing_time_seconds=0.1,
        )
    )
    app.state.supervisor = supervisor

    # Mock ingestion pipeline
    from src.models.schemas import IngestionResult
    pipeline = MagicMock()
    pipeline.ingest_file.return_value = IngestionResult(
        document_id="test-id",
        filename="test.md",
        num_chunks=5,
        processing_time_seconds=0.5,
        status="success",
    )
    app.state.ingestion_pipeline = pipeline

    # Mock eval suite
    from src.models.schemas import EvaluationResponse
    eval_suite = MagicMock()
    eval_suite.run = AsyncMock(
        return_value=EvaluationResponse(
            aggregate_precision=0.8,
            aggregate_recall=0.9,
            aggregate_f1=0.85,
            average_answer_score=4.0,
            per_question=[],
        )
    )
    app.state.eval_suite = eval_suite

    return TestClient(app, raise_server_exceptions=False)
