"""
Reciprocal Rank Fusion (RRF) implementation.

Combines ranked result lists from multiple retrieval systems
using rank-based fusion rather than raw score averaging.

Formula:
    RRF_score(d) = Σ (1 / (k + rank_i(d)))

where k is a constant (default 60) and rank_i(d) is the rank
of document d in the i-th result list.
"""

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    k: int = None,
) -> list[dict]:
    """
    Fuse multiple ranked result lists using Reciprocal Rank Fusion.

    Args:
        result_lists: List of result lists. Each result must have a 'chunk_id' key.
        k: RRF constant (higher = less weight to top ranks). Default from config.

    Returns:
        Fused results sorted by RRF score descending.
        Each result includes the original metadata plus an 'rrf_score' field.
    """
    k = k or settings.rrf_k

    # Map chunk_id -> {rrf_score, best_result_data}
    fused: dict[str, dict] = {}

    for list_idx, results in enumerate(result_lists):
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]
            rrf_contribution = 1.0 / (k + rank)

            if chunk_id not in fused:
                # Use this result's data as the base
                fused[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                    "dense_score": None,
                    "bm25_score": None,
                    "dense_rank": None,
                    "bm25_rank": None,
                }

            fused[chunk_id]["rrf_score"] += rrf_contribution

            # Track per-source scores and ranks
            if list_idx == 0:  # Dense results
                fused[chunk_id]["dense_score"] = result.get("score")
                fused[chunk_id]["dense_rank"] = rank
            elif list_idx == 1:  # BM25 results
                fused[chunk_id]["bm25_score"] = result.get("score")
                fused[chunk_id]["bm25_rank"] = rank

    # Sort by RRF score descending
    sorted_results = sorted(
        fused.values(), key=lambda x: x["rrf_score"], reverse=True
    )

    logger.debug(
        f"RRF: {sum(len(r) for r in result_lists)} inputs -> "
        f"{len(sorted_results)} unique results (k={k})"
    )

    return sorted_results
