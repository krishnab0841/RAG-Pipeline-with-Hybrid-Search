"""
Citation generator.

Extracts citation references from the LLM's generated answer and maps
them back to the actual retrieved chunks. Produces structured citation
objects for the API response.
"""

import re
from typing import Optional

from app.core.logging import get_logger
from app.schemas.query import CitationSource

logger = get_logger(__name__)

# Pattern to find citation references like [1], [2], [3]
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def extract_citations(
    answer: str,
    chunks: list[dict],
) -> list[CitationSource]:
    """
    Extract citation references from the LLM answer and map them to chunks.

    Args:
        answer: The LLM-generated answer text.
        chunks: The context chunks that were sent to the LLM (in order).

    Returns:
        List of CitationSource objects for cited chunks.
    """
    # Find all citation numbers in the answer
    cited_numbers = set()
    for match in CITATION_PATTERN.finditer(answer):
        try:
            num = int(match.group(1))
            cited_numbers.add(num)
        except ValueError:
            continue

    if not cited_numbers:
        logger.debug("No citations found in LLM answer")
        return []

    citations: list[CitationSource] = []

    for num in sorted(cited_numbers):
        # Citation numbers are 1-indexed, chunks list is 0-indexed
        idx = num - 1

        if 0 <= idx < len(chunks):
            chunk = chunks[idx]
            text = chunk.get("text", "")
            # Create a short snippet (first 200 chars)
            snippet = text[:200].strip()
            if len(text) > 200:
                snippet += "..."

            citation = CitationSource(
                citation_id=num,
                document_name=chunk.get("document_name", "Unknown"),
                page=chunk.get("page"),
                section=chunk.get("section"),
                chunk_id=chunk.get("chunk_id", ""),
                text_snippet=snippet,
                reranker_score=chunk.get("reranker_score"),
            )
            citations.append(citation)
        else:
            logger.warning(
                f"Citation [{num}] references non-existent chunk "
                f"(only {len(chunks)} chunks available)"
            )

    logger.info(f"Extracted {len(citations)} valid citations from answer")
    return citations
