"""
FastAPI application entry point.

Registers all API routes, configures CORS, exception handlers,
and serves the static frontend.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import RAGBaseException, handle_rag_exception
from app.api.routes_health import router as health_router
from app.api.routes_documents import router as documents_router
from app.api.routes_query import router as query_router

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    logger.info("=" * 60)
    logger.info("RAG Pipeline starting up...")
    logger.info(f"  Qdrant URL:       {settings.qdrant_url}")
    logger.info(f"  Ollama URL:       {settings.ollama_base_url}")
    logger.info(f"  Ollama Model:     {settings.ollama_model}")
    logger.info(f"  Embedding Model:  {settings.embedding_model}")
    logger.info(f"  Reranker Model:   {settings.reranker_model}")
    logger.info(f"  Collection:       {settings.qdrant_collection}")
    logger.info("=" * 60)

    # Ensure data directories exist
    settings.uploads_dir
    settings.processed_dir
    settings.bm25_index_dir

    yield

    logger.info("RAG Pipeline shutting down...")


app = FastAPI(
    title="RAG Pipeline",
    description=(
        "A production-style Hybrid Retrieval-Augmented Generation system "
        "for querying company documents. Uses dense + BM25 hybrid search, "
        "cross-encoder reranking, and local LLM generation with citation verification."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(query_router)


# Global exception handler for RAG exceptions
@app.exception_handler(RAGBaseException)
async def rag_exception_handler(request: Request, exc: RAGBaseException):
    """Convert RAG exceptions into clean HTTP error responses."""
    http_exc = handle_rag_exception(exc)
    return JSONResponse(
        status_code=http_exc.status_code,
        content={"detail": http_exc.detail},
    )


# Serve static frontend files
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    async def serve_frontend():
        """Serve the frontend index.html."""
        index_path = frontend_dir / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
        return JSONResponse(
            status_code=404, content={"detail": "Frontend not found"}
        )
