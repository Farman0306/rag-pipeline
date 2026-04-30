"""
FastAPI Application Entry Point
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes.ingest import router as ingest_router
from api.routes.query import router as query_router
from api.models.schemas import HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Global pipeline instance (initialized on startup)
pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and teardown the RAG pipeline."""
    global pipeline
    config_path = os.getenv("RAG_CONFIG", "configs/config.yaml")
    try:
        from src.pipeline import RAGPipeline
        pipeline = RAGPipeline.from_config(config_path)
        logger.info(f"RAG Pipeline initialized from: {config_path}")
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}", exc_info=True)
        pipeline = None
    yield
    logger.info("RAG Pipeline shutting down.")


app = FastAPI(
    title="RAG Pipeline API",
    description="""
## RAG Pipeline — Retrieval-Augmented Generation API

A production-grade RAG system supporting:
- 📄 Multi-format document ingestion (PDF, DOCX, TXT, HTML, URLs)
- 🔍 Hybrid retrieval (dense + BM25 with RRF fusion)
- 🔁 Cross-encoder reranking
- 🤖 Multi-provider LLM generation (OpenAI, Anthropic, Ollama)
- 📊 RAGAS-based evaluation

### Quick Start
1. **POST /ingest/** — Upload documents to the vector store
2. **POST /query/** — Ask questions and get grounded answers
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(ingest_router)
app.include_router(query_router)


@app.get("/", tags=["Root"])
async def root():
    return {"message": "RAG Pipeline API is running. Visit /docs for interactive documentation."}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """Check API health and pipeline status."""
    if pipeline is None:
        return JSONResponse(status_code=503, content={"status": "unhealthy", "detail": "Pipeline not initialized"})
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        vectorstore_count=pipeline.vector_store.count(),
        embedding_provider=pipeline.embedding_model.provider,
        llm_provider=pipeline.llm_chain.provider,
    )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error", "error_type": type(exc).__name__})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
