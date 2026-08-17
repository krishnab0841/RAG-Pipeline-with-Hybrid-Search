"""
Document management API routes.

Handles file upload, listing, and deletion.
All document processing (extraction, chunking, embedding) happens in the ingestion pipeline.
"""

import uuid
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, status

from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import (
    UnsupportedFileTypeError,
    DocumentProcessingError,
    handle_rag_exception,
    RAGBaseException,
)
from app.schemas.documents import (
    UploadResponse,
    MultiUploadResponse,
    DocumentListResponse,
    DocumentMetadata,
    DeleteResponse,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])

# Supported file extensions
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# In-memory document registry (will be populated by ingestion pipeline)
# Maps document_id -> DocumentMetadata
document_registry: dict[str, DocumentMetadata] = {}


def _validate_file(file: UploadFile) -> str:
    """Validate uploaded file type and return the extension."""
    if not file.filename:
        raise UnsupportedFileTypeError("Filename is required")

    # Sanitize filename — prevent path traversal
    safe_name = Path(file.filename).name
    ext = Path(safe_name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    return ext


@router.post("/upload", response_model=MultiUploadResponse)
async def upload_documents(files: list[UploadFile] = File(...)):
    """
    Upload one or more documents for ingestion.

    Supports: PDF, DOCX, TXT, MD
    """
    results: list[UploadResponse] = []
    errors: list[dict] = []

    for file in files:
        try:
            ext = _validate_file(file)
            safe_name = Path(file.filename).name

            # Read file content
            content = await file.read()

            # Check file size
            if len(content) > settings.max_upload_size_bytes:
                raise DocumentProcessingError(
                    f"File '{safe_name}' exceeds maximum size of {settings.max_upload_size_mb}MB"
                )

            if len(content) == 0:
                raise DocumentProcessingError(f"File '{safe_name}' is empty")

            # Generate unique document ID
            document_id = f"doc_{uuid.uuid4().hex[:12]}"

            # Save file to uploads directory
            upload_path = settings.uploads_dir / f"{document_id}_{safe_name}"
            upload_path.write_bytes(content)

            logger.info(
                f"File saved: {safe_name} ({len(content)} bytes) -> {document_id}"
            )

            # Run ingestion pipeline
            start_time = time.time()

            try:
                from app.rag.pipeline import rag_pipeline

                num_chunks = await rag_pipeline.ingest_document(
                    document_id=document_id,
                    document_name=safe_name,
                    file_path=upload_path,
                    file_type=ext,
                )
            except Exception as e:
                # Clean up saved file on ingestion failure
                upload_path.unlink(missing_ok=True)
                raise DocumentProcessingError(
                    f"Ingestion failed for '{safe_name}': {str(e)}"
                )

            elapsed = time.time() - start_time

            # Register document
            metadata = DocumentMetadata(
                document_id=document_id,
                document_name=safe_name,
                file_type=ext,
                num_chunks=num_chunks,
                file_size_bytes=len(content),
            )
            document_registry[document_id] = metadata

            logger.info(
                f"Ingested '{safe_name}': {num_chunks} chunks in {elapsed:.1f}s"
            )

            results.append(
                UploadResponse(
                    document_id=document_id,
                    document_name=safe_name,
                    num_chunks=num_chunks,
                    message=f"Successfully ingested with {num_chunks} chunks",
                )
            )

        except RAGBaseException as e:
            logger.warning(f"Upload error for '{file.filename}': {e.message}")
            errors.append({"filename": file.filename, "error": e.message})
        except Exception as e:
            logger.error(f"Unexpected error for '{file.filename}': {e}")
            errors.append({"filename": file.filename, "error": "Internal processing error"})

    if not results and errors:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": "All uploads failed", "errors": errors},
        )

    return MultiUploadResponse(results=results, errors=errors)


@router.get("", response_model=DocumentListResponse)
async def list_documents():
    """List all uploaded documents with metadata."""
    docs = list(document_registry.values())
    return DocumentListResponse(documents=docs, total=len(docs))


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: str):
    """
    Delete a document and all its chunks from:
    - Qdrant vector store
    - BM25 index
    - Document registry
    - Upload file
    """
    if document_id not in document_registry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found",
        )

    doc_meta = document_registry[document_id]

    try:
        from app.rag.pipeline import rag_pipeline

        await rag_pipeline.delete_document(document_id)
    except Exception as e:
        logger.error(f"Error deleting document data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete document data: {str(e)}",
        )

    # Remove from registry
    del document_registry[document_id]

    # Remove upload file
    for f in settings.uploads_dir.glob(f"{document_id}_*"):
        f.unlink(missing_ok=True)

    logger.info(f"Deleted document '{document_id}' ({doc_meta.document_name})")

    return DeleteResponse(
        document_id=document_id,
        message=f"Document '{doc_meta.document_name}' deleted successfully",
    )
