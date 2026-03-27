"""Analysis endpoints: document comparison and full report generation."""

import logging
import time

from fastapi import APIRouter, Request

from src.models.schemas import (
    CompareRequest,
    QueryResponse,
    ReportRequest,
    ReportResult,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/compare", response_model=QueryResponse)
async def compare_documents(body: CompareRequest, request: Request) -> QueryResponse:
    """Compare information across ingested documents."""
    supervisor = request.app.state.supervisor
    return await supervisor.run(query=body.query, mode="analyze")


@router.post("/report", response_model=ReportResult)
async def generate_report(body: ReportRequest, request: Request) -> ReportResult:
    """Generate a comprehensive analysis report across all ingested documents."""
    start = time.time()
    supervisor = request.app.state.supervisor

    response = await supervisor.run(query=body.topic, mode="report")

    # Extract the report result from agent outputs if available
    elapsed = time.time() - start
    logger.info("Report generated in %.2fs", elapsed)

    return ReportResult(
        report_markdown=response.answer,
        sections=[],  # Sections extracted during report writing
    )
