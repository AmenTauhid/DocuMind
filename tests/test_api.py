"""Tests for FastAPI API endpoints."""

import io

from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Test the health check endpoint."""

    def test_health_returns_ok(self, test_client: TestClient) -> None:
        """GET /health should return 200 with healthy status."""
        response = test_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


class TestDocumentEndpoints:
    """Test document management endpoints."""

    def test_upload_file(self, test_client: TestClient) -> None:
        """POST /documents/upload should accept a file and return ingestion stats."""
        file_content = b"# Test Document\n\nSome test content."
        response = test_client.post(
            "/documents/upload",
            files={"file": ("test.md", io.BytesIO(file_content), "text/markdown")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["filename"] == "test.md"

    def test_upload_unsupported_type(self, test_client: TestClient) -> None:
        """POST /documents/upload with unsupported file type should return error."""
        response = test_client.post(
            "/documents/upload",
            files={"file": ("test.exe", io.BytesIO(b"binary"), "application/octet-stream")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "error"
        assert "Unsupported" in data["error"]

    def test_list_documents(self, test_client: TestClient) -> None:
        """GET /documents/ should return a list."""
        response = test_client.get("/documents/")
        assert response.status_code == 200
        assert isinstance(response.json(), list)


class TestQueryEndpoints:
    """Test query endpoints."""

    def test_query_returns_response(self, test_client: TestClient) -> None:
        """POST /query/ should return a query response."""
        response = test_client.post(
            "/query/",
            json={"query": "What is the PTO policy?", "mode": "auto"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "agent_trace" in data

    def test_simple_query(self, test_client: TestClient) -> None:
        """POST /query/simple should return a RAG-only response."""
        response = test_client.post(
            "/query/simple",
            json={"query": "How many PTO days?"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data


class TestAnalyzeEndpoints:
    """Test analysis endpoints."""

    def test_compare_documents(self, test_client: TestClient) -> None:
        """POST /analyze/compare should return a response."""
        response = test_client.post(
            "/analyze/compare",
            json={"query": "Compare the documents"},
        )
        assert response.status_code == 200

    def test_generate_report(self, test_client: TestClient) -> None:
        """POST /analyze/report should return a report."""
        response = test_client.post(
            "/analyze/report",
            json={"topic": "Analyze company health"},
        )
        assert response.status_code == 200


class TestEvalEndpoint:
    """Test evaluation endpoint."""

    def test_run_evaluation(self, test_client: TestClient) -> None:
        """POST /eval/run should return evaluation results."""
        response = test_client.post(
            "/eval/run",
            json={
                "cases": [
                    {
                        "question": "How many PTO days?",
                        "expected_answer": "20 days",
                        "expected_sources": ["company_policy.md"],
                    }
                ]
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "aggregate_precision" in data
        assert "average_answer_score" in data
