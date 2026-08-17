"""
Pydantic schemas for query-related API requests and responses.
"""

from typing import Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    question: str = Field(..., min_length=1, description="The user's question")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of final chunks")


class CitationSource(BaseModel):
    """A single citation source."""

    citation_id: int = Field(..., description="Citation number [1], [2], etc.")
    document_name: str
    page: Optional[int] = None
    section: Optional[str] = None
    chunk_id: str
    text_snippet: str = Field(..., description="Short excerpt from the chunk")
    reranker_score: Optional[float] = None


class RetrievalInfo(BaseModel):
    """Diagnostics about the retrieval pipeline."""

    dense_results: int = 0
    bm25_results: int = 0
    hybrid_results: int = 0
    reranked_results: int = 0
    top_reranker_score: Optional[float] = None


class QueryResponse(BaseModel):
    """Response from the /query endpoint."""

    answer: str
    grounded: bool = Field(
        ..., description="True if the answer is supported by retrieved context"
    )
    citation_verified: bool = Field(
        ..., description="True if all citations map to real retrieved chunks"
    )
    citations: list[CitationSource] = Field(default_factory=list)
    retrieval: RetrievalInfo = Field(default_factory=RetrievalInfo)


class HealthResponse(BaseModel):
    """Basic health check response."""

    status: str = "healthy"


class ComponentStatus(BaseModel):
    """Status of an individual component."""

    name: str
    status: str  # "healthy", "unhealthy", "unknown"
    message: Optional[str] = None


class DetailedHealthResponse(BaseModel):
    """Detailed health check with per-component status."""

    status: str
    components: list[ComponentStatus]
