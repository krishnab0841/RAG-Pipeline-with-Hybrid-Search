"""
Cross-Encoder reranker service.

Takes hybrid retrieval candidates and re-scores them using a
local cross-encoder model for higher precision relevance ranking.
"""

from typing import Optional
from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import RerankerError

logger = get_logger(__name__)


class RerankerService:
    """Reranks retrieval candidates using a local Cross-Encoder model."""

    def __init__(self):
        self._model: Optional[CrossEncoder] = None
        self._model_name = settings.reranker_model

    @property
    def model(self) -> CrossEncoder:
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            try:
                logger.info(f"Loading reranker model: {self._model_name}")
                self._model = CrossEncoder(self._model_name)
                logger.info(f"Reranker model loaded: {self._model_name}")
            except Exception as e:
                raise RerankerError(
                    f"Failed to load reranker model '{self._model_name}': {e}"
                )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = None,
        threshold: float = None,
    ) -> list[dict]:
        """
        Rerank candidate chunks using the cross-encoder.

        Args:
            query: The user's question.
            candidates: List of candidate chunk dicts (must have 'text' key).
            top_k: Maximum number of results to return.
            threshold: Minimum reranker score to include a result.

        Returns:
            Reranked and filtered list of chunks with 'reranker_score' added.
        """
        top_k = top_k or settings.rerank_top_k
        threshold = threshold if threshold is not None else settings.reranker_threshold

        if not candidates:
            return []

        try:
            # Prepare query-document pairs for the cross-encoder
            pairs = [(query, candidate["text"]) for candidate in candidates]

            # Score all pairs
            scores = self.model.predict(pairs)

            # Attach scores and sort
            scored_candidates = []
            for candidate, score in zip(candidates, scores):
                candidate_copy = {**candidate, "reranker_score": float(score)}
                scored_candidates.append(candidate_copy)

            # Sort by reranker score descending
            scored_candidates.sort(
                key=lambda x: x["reranker_score"], reverse=True
            )

            # Apply threshold filtering
            filtered = [
                c for c in scored_candidates if c["reranker_score"] >= threshold
            ]

            # Take top-k
            result = filtered[:top_k]

            logger.info(
                f"Reranking: {len(candidates)} candidates -> "
                f"{len(filtered)} above threshold ({threshold}) -> "
                f"{len(result)} final (top_k={top_k})"
            )

            if result:
                logger.debug(
                    f"Top reranker score: {result[0]['reranker_score']:.4f}, "
                    f"Bottom: {result[-1]['reranker_score']:.4f}"
                )

            return result

        except Exception as e:
            raise RerankerError(f"Reranking failed: {e}")


# Module-level singleton
reranker_service = RerankerService()
