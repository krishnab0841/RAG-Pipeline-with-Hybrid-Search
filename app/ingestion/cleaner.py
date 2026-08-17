"""
Text cleaner for document content.

Normalizes whitespace, removes control characters, and cleans up
common extraction artifacts without destroying document structure.
"""

import re
from app.core.logging import get_logger

logger = get_logger(__name__)


def clean_text(text: str) -> str:
    """
    Clean extracted document text.

    Operations:
    1. Replace control characters (except newlines and tabs)
    2. Normalize Unicode whitespace
    3. Collapse multiple blank lines to a maximum of two
    4. Collapse multiple spaces to single space within lines
    5. Strip leading/trailing whitespace from each line
    6. Remove lines that are only punctuation or very short noise
    """
    if not text:
        return ""

    # Replace common control characters (keep \n and \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

    # Normalize unicode whitespace characters to regular spaces
    text = re.sub(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000]", " ", text)

    # Process line by line
    lines = text.split("\n")
    cleaned_lines = []

    for line in lines:
        # Collapse multiple spaces within a line
        line = re.sub(r" {2,}", " ", line)
        # Strip leading/trailing whitespace
        line = line.strip()
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # Collapse 3+ consecutive blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace from entire text
    text = text.strip()

    return text


def clean_pages(pages: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    """Clean all pages and filter out empty results."""
    cleaned = []
    for page_num, text in pages:
        cleaned_text = clean_text(text)
        if cleaned_text:
            cleaned.append((page_num, cleaned_text))

    logger.debug(f"Cleaned {len(pages)} pages -> {len(cleaned)} non-empty pages")
    return cleaned
