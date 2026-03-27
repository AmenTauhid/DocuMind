"""FastAPI application entry point for DocuMind."""

import logging
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from rich.logging import RichHandler

from src.api.routes_analyze import router as analyze_router
from src.api.routes_documents import router as documents_router
from src.api.routes_eval import router as eval_router
from src.api.routes_query import router as query_router
from src.config import settings
from src.core.llm import get_llm
from src.core.vector_store import VectorStoreManager
from src.agents.supervisor import SupervisorAgent
from src.evaluation.metrics import EvaluationSuite
from src.ingestion.pipeline import IngestionPipeline

# Configure logging with Rich
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)],
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared resources on startup, clean up on shutdown."""
    logger.info("Starting DocuMind...")

    # Core components
    llm = get_llm()
    vector_store = VectorStoreManager()

    # Agents and pipelines
    supervisor = SupervisorAgent(llm, vector_store)
    ingestion_pipeline = IngestionPipeline(vector_store)
    eval_suite = EvaluationSuite(llm, vector_store, supervisor.researcher)

    # Attach to app state for access in route handlers
    app.state.llm = llm
    app.state.vector_store = vector_store
    app.state.supervisor = supervisor
    app.state.ingestion_pipeline = ingestion_pipeline
    app.state.eval_suite = eval_suite

    stats = vector_store.get_stats()
    logger.info("DocuMind ready — %d chunks in vector store", stats["total_chunks"])

    yield

    logger.info("Shutting down DocuMind...")


app = FastAPI(
    title="DocuMind",
    description="Multi-Agent Document Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)

# Include routers
app.include_router(documents_router, prefix="/documents", tags=["Documents"])
app.include_router(query_router, prefix="/query", tags=["Query"])
app.include_router(analyze_router, prefix="/analyze", tags=["Analysis"])
app.include_router(eval_router, prefix="/eval", tags=["Evaluation"])

# Serve static files (frontend)
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_frontend() -> FileResponse:
    """Serve the frontend UI."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    return {"status": "healthy", "service": "DocuMind"}


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    """Handle validation errors with 400 status."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(FileNotFoundError)
async def not_found_handler(request: Request, exc: FileNotFoundError) -> JSONResponse:
    """Handle missing resources with 404 status."""
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler — never expose raw exceptions to clients."""
    logger.error("Unhandled error: %s", exc, exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
