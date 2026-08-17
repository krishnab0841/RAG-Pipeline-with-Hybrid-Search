"""
Hybrid retriever combining dense + BM25 retrieval with RRF fusion.

Orchestrates both retrieval paths and merges results.
"""

from app.core.config import settings
from app.core.logging import get_logger
from app.retrieval.dense_retriever import dense_retriever
from app.retrieval.bm25_retriever import bm25_service
from app.retrieval.rrf import reciprocal_rank_fusion

logger = get_logger(__name__)


class HybridRetriever:
    """Combines dense and BM25 retrieval using Reciprocal Rank Fusion."""

    def search(
        self,
        query: str,
        dense_top_k: int = None,
        bm25_top_k: int = None,
    ) -> tuple[list[dict], int, int]:
        """
        Perform hybrid retrieval.

        Args:
            query: User's question.
            dense_top_k: Number of dense results to retrieve.
            bm25_top_k: Number of BM25 results to retrieve.

        Returns:
            Tuple of (fused_results, dense_count, bm25_count)
        """
        dense_top_k = dense_top_k or settings.dense_top_k
        bm25_top_k = bm25_top_k or settings.bm25_top_k

        # Dense retrieval
        try:
            dense_results = dense_retriever.search(query, top_k=dense_top_k)
        except Exception as e:
            logger.error(f"Dense retrieval failed: {e}")
            dense_results = []

        # BM25 retrieval
        try:
            bm25_results = bm25_service.search(query, top_k=bm25_top_k)
        except Exception as e:
            logger.error(f"BM25 retrieval failed: {e}")
            bm25_results = []

        dense_count = len(dense_results)
        bm25_count = len(bm25_results)

        if not dense_results and not bm25_results:
            logger.warning("Both retrieval methods returned no results")
            return [], 0, 0

        # Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion([dense_results, bm25_results])

        logger.info(
            f"Hybrid retrieval: dense={dense_count}, bm25={bm25_count}, "
            f"fused={len(fused)}"
        )

        return fused, dense_count, bm25_count


# Module-level singleton
hybrid_retriever = HybridRetriever()
