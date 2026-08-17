"""
Custom exception classes for the RAG pipeline.

These map to specific HTTP error responses and provide clear error messages
without exposing internal stack traces to API consumers.
"""

from fastapi import HTTPException, status


class RAGBaseException(Exception):
    """Base exception for all RAG pipeline errors."""

    def __init__(self, message: str = "An internal error occurred"):
        self.message = message
        super().__init__(self.message)


class DocumentProcessingError(RAGBaseException):
    """Raised when document ingestion or processing fails."""
    pass


class UnsupportedFileTypeError(RAGBaseException):
    """Raised when an uploaded file has an unsupported extension."""
    pass


class EmptyDocumentError(RAGBaseException):
    """Raised when a document contains no extractable text."""
    pass


class EmbeddingError(RAGBaseException):
    """Raised when embedding generation fails."""
    pass


class VectorStoreError(RAGBaseException):
    """Raised when Qdrant operations fail."""
    pass


class BM25Error(RAGBaseException):
    """Raised when BM25 indexing or search fails."""
    pass


class RerankerError(RAGBaseException):
    """Raised when the cross-encoder reranker fails."""
    pass


class LLMError(RAGBaseException):
    """Raised when the Ollama LLM call fails."""
    pass


class CitationError(RAGBaseException):
    """Raised when citation generation or verification fails."""
    pass


def raise_http_error(
    status_code: int,
    detail: str,
) -> None:
    """Raise an HTTPException with a clean error message."""
    raise HTTPException(status_code=status_code, detail=detail)


def handle_rag_exception(exc: RAGBaseException) -> HTTPException:
    """Map RAG exceptions to appropriate HTTP responses."""
    error_map = {
        UnsupportedFileTypeError: status.HTTP_400_BAD_REQUEST,
        EmptyDocumentError: status.HTTP_400_BAD_REQUEST,
        DocumentProcessingError: status.HTTP_422_UNPROCESSABLE_ENTITY,
        EmbeddingError: status.HTTP_503_SERVICE_UNAVAILABLE,
        VectorStoreError: status.HTTP_503_SERVICE_UNAVAILABLE,
        BM25Error: status.HTTP_500_INTERNAL_SERVER_ERROR,
        RerankerError: status.HTTP_503_SERVICE_UNAVAILABLE,
        LLMError: status.HTTP_503_SERVICE_UNAVAILABLE,
        CitationError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    }
    status_code = error_map.get(type(exc), status.HTTP_500_INTERNAL_SERVER_ERROR)
    return HTTPException(status_code=status_code, detail=exc.message)
