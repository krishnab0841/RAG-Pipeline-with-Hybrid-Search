"""
Health check API routes.

Provides basic and detailed health endpoints for monitoring
the status of all pipeline components.
"""

from fastapi import APIRouter
import httpx

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.query import (
    HealthResponse,
    DetailedHealthResponse,
    ComponentStatus,
)
from app.vectorstore.qdrant_service import qdrant_service

logger = get_logger(__name__)

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Basic health check — returns 200 if the API is running."""
    return HealthResponse(status="healthy")


@router.get("/health/details", response_model=DetailedHealthResponse)
async def detailed_health_check():
    """
    Detailed health check that probes each component:
    - FastAPI (always healthy if we reach here)
    - Qdrant
    - Ollama
    - Embedding model
    - Reranker model
    """
    components: list[ComponentStatus] = []

    # FastAPI
    components.append(
        ComponentStatus(name="fastapi", status="healthy", message="API is running")
    )

    # Qdrant
    try:
        healthy = qdrant_service.is_healthy()
        components.append(
            ComponentStatus(
                name="qdrant",
                status="healthy" if healthy else "unhealthy",
                message=f"Connected to {settings.qdrant_url}" if healthy else "Cannot reach Qdrant",
            )
        )
    except Exception as e:
        components.append(
            ComponentStatus(name="qdrant", status="unhealthy", message=str(e))
        )

    # Ollama
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                model_available = any(
                    settings.ollama_model in m for m in models
                )
                components.append(
                    ComponentStatus(
                        name="ollama",
                        status="healthy" if model_available else "degraded",
                        message=(
                            f"Model '{settings.ollama_model}' available"
                            if model_available
                            else f"Model '{settings.ollama_model}' not found. Available: {models[:5]}"
                        ),
                    )
                )
            else:
                components.append(
                    ComponentStatus(
                        name="ollama",
                        status="unhealthy",
                        message=f"Ollama returned status {resp.status_code}",
                    )
                )
    except Exception:
        components.append(
            ComponentStatus(
                name="ollama",
                status="unhealthy",
                message=f"Cannot reach Ollama at {settings.ollama_base_url}",
            )
        )

    # Embedding model (report config, actual loading is lazy)
    components.append(
        ComponentStatus(
            name="embedding_model",
            status="healthy",
            message=f"Configured: {settings.embedding_model}",
        )
    )

    # Reranker model
    components.append(
        ComponentStatus(
            name="reranker_model",
            status="healthy",
            message=f"Configured: {settings.reranker_model}",
        )
    )

    overall = "healthy"
    if any(c.status == "unhealthy" for c in components):
        overall = "degraded"

    return DetailedHealthResponse(status=overall, components=components)
