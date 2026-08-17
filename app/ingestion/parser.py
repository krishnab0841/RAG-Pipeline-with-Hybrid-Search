"""
Document parser — orchestrates loading and cleaning.

This module ties together the loader and cleaner to produce
clean page-level text from a raw document file.
"""

from pathlib import Path
from typing import Optional

from app.core.logging import get_logger
from app.ingestion.loaders import load_document, PagedText
from app.ingestion.cleaner import clean_pages

logger = get_logger(__name__)


def parse_document(file_path: Path, file_type: str) -> PagedText:
    """
    Parse a document file into clean, page-level text.

    Steps:
    1. Load raw text using the appropriate loader
    2. Clean each page's text
    3. Filter out empty pages

    Args:
        file_path: Path to the document on disk.
        file_type: File extension (e.g., '.pdf').

    Returns:
        List of (page_number, cleaned_text) tuples.
    """
    logger.info(f"Parsing document: {file_path.name} (type={file_type})")

    # Step 1: Load raw text
    raw_pages = load_document(file_path, file_type)

    # Step 2 & 3: Clean and filter
    cleaned_pages = clean_pages(raw_pages)

    logger.info(
        f"Parsed '{file_path.name}': "
        f"{len(raw_pages)} raw pages -> {len(cleaned_pages)} clean pages"
    )

    return cleaned_pages
