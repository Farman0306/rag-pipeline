"""Ingestion API routes."""

import logging
from fastapi import APIRouter, HTTPException, BackgroundTasks
from api.models.schemas import IngestRequest, IngestResponse, ErrorResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ingest", tags=["Ingestion"])


@router.post(
    "/",
    response_model=IngestResponse,
    summary="Ingest documents",
    description="Load, chunk, embed, and store documents from a file path, directory, or URL.",
)
async def ingest_documents(request: IngestRequest):
    """Ingest documents into the vector store."""
    from api.main import pipeline
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    try:
        summary = pipeline.ingest(request.source, show_progress=request.show_progress)
        return IngestResponse(**summary)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@router.delete(
    "/collection",
    summary="Clear vector store",
    description="Delete all documents from the vector store collection.",
)
async def clear_collection():
    """Delete all stored vectors."""
    from api.main import pipeline
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    try:
        pipeline.vector_store.delete_collection()
        return {"status": "success", "message": "Collection cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
