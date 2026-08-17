"""
Query API routes.

Accepts user questions, runs the full RAG pipeline, and returns
grounded answers with citations and retrieval diagnostics.
"""

from fastapi import APIRouter, HTTPException, status

from app.core.logging import get_logger
from app.core.exceptions import RAGBaseException, handle_rag_exception
from app.schemas.query import QueryRequest, QueryResponse

logger = get_logger(__name__)

router = APIRouter(tags=["Query"])


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Ask a question against the uploaded documents.

    The pipeline performs:
    1. Dense retrieval (Qdrant)
    2. BM25 keyword search
    3. Reciprocal Rank Fusion
    4. Cross-Encoder reranking
    5. LLM generation with grounding prompt
    6. Citation extraction and verification
    """
    try:
        from app.rag.pipeline import rag_pipeline

        response = await rag_pipeline.query(
            question=request.question,
            top_k=request.top_k,
        )
        return response

    except RAGBaseException as e:
        logger.error(f"RAG pipeline error: {e.message}")
        http_exc = handle_rag_exception(e)
        raise http_exc
    except Exception as e:
        logger.error(f"Unexpected query error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing your question",
        )
