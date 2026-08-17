"""
Metadata extraction from document text.

Detects section headings and structural information that can be
attached to chunks for better retrieval and citation quality.
"""

import re
from typing import Optional

from app.core.logging import get_logger

logger = get_logger(__name__)


# Patterns for detecting section headings
HEADING_PATTERNS = [
    # Markdown headings: # Heading, ## Heading
    re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE),
    # ALLCAPS headings (common in PDFs): "INTRODUCTION", "1. OVERVIEW"
    re.compile(r"^(\d+\.?\s+)?([A-Z][A-Z\s]{3,})$", re.MULTILINE),
    # Numbered sections: "1.1 Introduction", "2.3.1 Details"
    re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][a-zA-Z\s]+)$", re.MULTILINE),
]


def extract_headings(text: str) -> list[tuple[int, str]]:
    """
    Extract section headings and their character positions from text.

    Returns:
        List of (char_position, heading_text) tuples, sorted by position.
    """
    headings: list[tuple[int, str]] = []

    for pattern in HEADING_PATTERNS:
        for match in pattern.finditer(text):
            # Get the full heading text (last capturing group)
            heading_text = match.group(match.lastindex).strip()
            # Skip very short headings (likely noise)
            if len(heading_text) >= 3:
                headings.append((match.start(), heading_text))

    # Sort by position and deduplicate nearby headings
    headings.sort(key=lambda x: x[0])
    return _deduplicate_headings(headings)


def _deduplicate_headings(
    headings: list[tuple[int, str]], min_distance: int = 5
) -> list[tuple[int, str]]:
    """Remove duplicate headings that are very close together."""
    if not headings:
        return headings

    result = [headings[0]]
    for pos, text in headings[1:]:
        last_pos, last_text = result[-1]
        # Skip if same text and very close position
        if text == last_text and abs(pos - last_pos) < min_distance:
            continue
        result.append((pos, text))

    return result


def get_section_for_position(
    char_position: int, headings: list[tuple[int, str]]
) -> Optional[str]:
    """
    Given a character position in the document text, find the most recent
    heading that appears before that position.
    """
    current_section = None
    for heading_pos, heading_text in headings:
        if heading_pos <= char_position:
            current_section = heading_text
        else:
            break
    return current_section


def extract_document_metadata(text: str, document_name: str) -> dict:
    """
    Extract document-level metadata.

    Returns:
        Dictionary with metadata fields.
    """
    word_count = len(text.split())
    char_count = len(text)
    headings = extract_headings(text)

    metadata = {
        "document_name": document_name,
        "word_count": word_count,
        "char_count": char_count,
        "num_sections": len(headings),
        "sections": [h[1] for h in headings[:20]],  # Cap at 20
    }

    logger.debug(
        f"Metadata for '{document_name}': "
        f"{word_count} words, {len(headings)} sections"
    )

    return metadata
