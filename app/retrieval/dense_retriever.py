"""
Dense retrieval service.

Wraps the embedding service and Qdrant to perform
semantic similarity search on user queries.
"""

from app.core.config import settings
from app.core.logging import get_logger
from app.embeddings.embedding_service import embedding_service
from app.vectorstore.qdrant_service import qdrant_service

logger = get_logger(__name__)


class DenseRetriever:
    """Performs dense (semantic) vector retrieval via Qdrant."""

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """
        Embed the query and search Qdrant for similar chunks.

        Returns list of dicts with chunk metadata and similarity score.
        """
        top_k = top_k or settings.dense_top_k

        # Generate query embedding
        query_vector = embedding_service.embed_query(query)

        # Search Qdrant
        results = qdrant_service.search(
            query_vector=query_vector,
            top_k=top_k,
        )

        # Add rank information
        for rank, result in enumerate(results, start=1):
            result["rank"] = rank

        logger.debug(f"Dense retrieval: {len(results)} results for query")
        return results


# Module-level singleton
dense_retriever = DenseRetriever()
