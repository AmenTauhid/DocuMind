"""Query endpoints: full multi-agent pipeline and lightweight RAG-only."""

import logging
import time

from fastapi import APIRouter, Request

from src.models.schemas import QueryRequest, QueryResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/", response_model=QueryResponse)
async def query(body: QueryRequest, request: Request) -> QueryResponse:
    """Main query endpoint — routes through the supervisor agent pipeline."""
    supervisor = request.app.state.supervisor
    return await supervisor.run(query=body.query, mode=body.mode)


@router.post("/simple", response_model=QueryResponse)
async def simple_query(body: QueryRequest, request: Request) -> QueryResponse:
    """Lightweight RAG-only endpoint — bypasses the multi-agent supervisor."""
    start = time.time()
    researcher = request.app.state.supervisor.researcher
    result = await researcher.research(body.query)

    elapsed = time.time() - start
    return QueryResponse(
        answer=result.answer,
        sources=result.sources,
        agent_trace=["researcher"],
        processing_time_seconds=round(elapsed, 3),
    )
