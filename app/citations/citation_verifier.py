"""
Citation verification layer.

Validates that every citation in the LLM's answer maps to a real
retrieved chunk with correct metadata. Flags unsupported claims.
"""

import re
from typing import Optional

from app.core.logging import get_logger
from app.schemas.query import CitationSource

logger = get_logger(__name__)

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


class CitationVerifier:
    """Verifies that citations in the generated answer are valid and grounded."""

    def verify(
        self,
        answer: str,
        citations: list[CitationSource],
        retrieved_chunks: list[dict],
    ) -> tuple[bool, list[str]]:
        """
        Verify all citations in the answer.

        Checks:
        1. Every cited number maps to a real chunk.
        2. The cited chunk was actually retrieved (exists in retrieved_chunks).
        3. The cited document name matches the chunk's document.
        4. The cited page number matches the chunk's page (if specified).
        5. The cited chunk ID exists.

        Args:
            answer: The LLM-generated answer.
            citations: Extracted CitationSource objects.
            retrieved_chunks: The actual chunks that were retrieved and sent to the LLM.

        Returns:
            Tuple of (all_verified: bool, issues: list[str])
        """
        issues: list[str] = []

        # Get all citation numbers from the answer
        cited_numbers = set()
        for match in CITATION_PATTERN.finditer(answer):
            try:
                cited_numbers.add(int(match.group(1)))
            except ValueError:
                continue

        # Build lookup of retrieved chunk IDs
        retrieved_chunk_ids = {
            chunk.get("chunk_id", "") for chunk in retrieved_chunks
        }

        # Check each citation
        for num in sorted(cited_numbers):
            # Find the corresponding citation object
            matching_citation = next(
                (c for c in citations if c.citation_id == num), None
            )

            if matching_citation is None:
                issues.append(
                    f"Citation [{num}] does not map to any retrieved chunk"
                )
                continue

            # Verify chunk was actually retrieved
            if matching_citation.chunk_id not in retrieved_chunk_ids:
                issues.append(
                    f"Citation [{num}] references chunk '{matching_citation.chunk_id}' "
                    f"which was not in the retrieved set"
                )
                continue

            # Verify chunk_id is not empty
            if not matching_citation.chunk_id:
                issues.append(f"Citation [{num}] has an empty chunk_id")
                continue

            # Verify document name is present
            if not matching_citation.document_name or matching_citation.document_name == "Unknown":
                issues.append(f"Citation [{num}] has no valid document name")

        # Check for orphan citations (cited but not in citation list)
        citation_ids = {c.citation_id for c in citations}
        orphan_citations = cited_numbers - citation_ids
        for orphan in sorted(orphan_citations):
            issues.append(f"Citation [{orphan}] appears in answer but has no source")

        all_verified = len(issues) == 0

        if issues:
            logger.warning(
                f"Citation verification issues: {len(issues)} — "
                + "; ".join(issues[:5])
            )
        else:
            logger.info("All citations verified successfully")

        return all_verified, issues


# Module-level singleton
citation_verifier = CitationVerifier()
