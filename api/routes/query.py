"""Query API routes."""

import logging
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from api.models.schemas import QueryRequest, QueryResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/query", tags=["Query"])


@router.post(
    "/",
    response_model=QueryResponse,
    summary="Query the RAG pipeline",
    description="Retrieve relevant context and generate a grounded answer using the LLM.",
)
async def query(request: QueryRequest):
    """Run a RAG query and return an answer with sources."""
    from api.main import pipeline
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    try:
        result = pipeline.query(
            question=request.question,
            top_k=request.top_k,
            filters=request.filters,
            return_context=request.return_context,
        )
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@router.post(
    "/stream",
    summary="Stream query response",
    description="Stream the LLM response token by token using Server-Sent Events.",
)
async def stream_query(request: QueryRequest):
    """Stream answer tokens in real time."""
    from api.main import pipeline
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")

    def token_generator():
        try:
            for token in pipeline.stream_query(request.question, top_k=request.top_k):
                yield f"data: {token}\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return StreamingResponse(token_generator(), media_type="text/event-stream")
