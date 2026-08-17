"""
Pydantic schemas for document-related API requests and responses.
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A single chunk of a document with metadata."""

    chunk_id: str = Field(..., description="Unique chunk identifier")
    document_id: str = Field(..., description="Parent document identifier")
    document_name: str = Field(..., description="Original filename")
    page: Optional[int] = Field(None, description="Page number (if applicable)")
    section: Optional[str] = Field(None, description="Section heading (if detected)")
    text: str = Field(..., description="Chunk text content")
    source: str = Field(..., description="Source filename")


class DocumentMetadata(BaseModel):
    """Metadata for an uploaded document."""

    document_id: str
    document_name: str
    file_type: str
    num_chunks: int
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)
    file_size_bytes: Optional[int] = None


class DocumentListResponse(BaseModel):
    """Response for listing all documents."""

    documents: list[DocumentMetadata]
    total: int


class UploadResponse(BaseModel):
    """Response after uploading document(s)."""

    document_id: str
    document_name: str
    num_chunks: int
    message: str


class MultiUploadResponse(BaseModel):
    """Response for multi-file uploads."""

    results: list[UploadResponse]
    errors: list[dict] = Field(default_factory=list)


class DeleteResponse(BaseModel):
    """Response after deleting a document."""

    document_id: str
    message: str
