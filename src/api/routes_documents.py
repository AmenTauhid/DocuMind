"""Document management endpoints: upload, list, delete."""

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Request, UploadFile

from src.models.schemas import DocumentInfo, IngestionResult

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@router.post("/upload", response_model=IngestionResult)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
) -> IngestionResult:
    """Upload and ingest a document (PDF, DOCX, TXT, or MD)."""
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        return IngestionResult(
            document_id="",
            filename=filename,
            num_chunks=0,
            processing_time_seconds=0,
            status="error",
            error=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # Save to temp file (delete=False needed on Windows)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    try:
        content = await file.read()
        tmp.write(content)
        tmp.close()

        pipeline = request.app.state.ingestion_pipeline
        result = pipeline.ingest_file(tmp.name, filename)
        return result
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@router.get("/", response_model=list[DocumentInfo])
async def list_documents(request: Request) -> list[DocumentInfo]:
    """List all ingested documents with metadata."""
    vector_store = request.app.state.vector_store
    return vector_store.list_documents()


@router.delete("/{collection_name}")
async def delete_collection(collection_name: str, request: Request) -> dict:
    """Remove a document collection."""
    vector_store = request.app.state.vector_store
    vector_store.delete_collection(collection_name)
    return {"status": "deleted", "collection": collection_name}
