"""
Structure-aware document chunker.

Splits documents into overlapping chunks that respect sentence boundaries,
preserve page numbers, detect section headings, and maintain document identity.
"""

import re
from typing import Optional

from app.core.config import settings
from app.core.logging import get_logger
from app.ingestion.metadata import extract_headings, get_section_for_position
from app.schemas.documents import DocumentChunk

logger = get_logger(__name__)

# Simple sentence boundary pattern
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _estimate_word_count(text: str) -> int:
    """Estimate word count (used as a proxy for token count)."""
    return len(text.split())


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences, trying to preserve natural boundaries."""
    # First split on double newlines (paragraph boundaries)
    paragraphs = re.split(r"\n{2,}", text)
    sentences = []

    for para in paragraphs:
        if not para.strip():
            continue
        # Split on sentence-ending punctuation followed by space and capital
        parts = SENTENCE_END.split(para)
        for part in parts:
            stripped = part.strip()
            if stripped:
                sentences.append(stripped)

    return sentences


def chunk_text(
    text: str,
    document_id: str,
    document_name: str,
    page_number: Optional[int] = None,
    chunk_size: int = None,
    chunk_overlap: int = None,
    start_chunk_index: int = 0,
) -> list[DocumentChunk]:
    """
    Split text into overlapping chunks that respect sentence boundaries.

    Args:
        text: The text to chunk.
        document_id: Parent document identifier.
        document_name: Original filename.
        page_number: Page number (if available).
        chunk_size: Target chunk size in words (default from config).
        chunk_overlap: Overlap in words (default from config).
        start_chunk_index: Starting index for chunk numbering.

    Returns:
        List of DocumentChunk objects with metadata.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    if not text.strip():
        return []

    # Extract headings for section detection
    headings = extract_headings(text)

    # Split into sentences
    sentences = _split_into_sentences(text)

    if not sentences:
        return []

    chunks: list[DocumentChunk] = []
    current_words: list[str] = []
    current_sentences: list[str] = []
    current_char_position = 0  # Track position for section detection
    chunk_index = start_chunk_index

    for sentence in sentences:
        sentence_words = sentence.split()
        sentence_word_count = len(sentence_words)

        # If adding this sentence exceeds chunk_size and we have content
        if (
            _estimate_word_count(" ".join(current_sentences)) + sentence_word_count
            > chunk_size
            and current_sentences
        ):
            # Create a chunk from current sentences
            chunk_text_content = " ".join(current_sentences)
            section = get_section_for_position(current_char_position, headings)

            chunk = DocumentChunk(
                chunk_id=f"{document_id}_chunk_{chunk_index:04d}",
                document_id=document_id,
                document_name=document_name,
                page=page_number,
                section=section,
                text=chunk_text_content,
                source=document_name,
            )
            chunks.append(chunk)
            chunk_index += 1

            # Calculate overlap: keep last N words worth of sentences
            overlap_sentences = []
            overlap_word_count = 0
            for s in reversed(current_sentences):
                s_words = len(s.split())
                if overlap_word_count + s_words > chunk_overlap:
                    break
                overlap_sentences.insert(0, s)
                overlap_word_count += s_words

            current_sentences = overlap_sentences
            current_char_position = max(
                0, current_char_position - len(" ".join(overlap_sentences))
            )

        current_sentences.append(sentence)
        current_char_position += len(sentence) + 1

    # Don't forget the last chunk
    if current_sentences:
        chunk_text_content = " ".join(current_sentences)
        section = get_section_for_position(current_char_position, headings)

        chunk = DocumentChunk(
            chunk_id=f"{document_id}_chunk_{chunk_index:04d}",
            document_id=document_id,
            document_name=document_name,
            page=page_number,
            section=section,
            text=chunk_text_content,
            source=document_name,
        )
        chunks.append(chunk)

    logger.info(
        f"Chunked text into {len(chunks)} chunks "
        f"(target size={chunk_size}, overlap={chunk_overlap})"
    )

    return chunks


def chunk_document(
    pages: list[tuple[Optional[int], str]],
    document_id: str,
    document_name: str,
) -> list[DocumentChunk]:
    """
    Chunk a multi-page document.

    For documents with page information (PDF), chunks are created per-page
    to preserve accurate page numbers. For single-page documents (DOCX, TXT, MD),
    the entire text is chunked at once.
    """
    all_chunks: list[DocumentChunk] = []
    chunk_index = 0

    for page_num, text in pages:
        page_chunks = chunk_text(
            text=text,
            document_id=document_id,
            document_name=document_name,
            page_number=page_num,
            start_chunk_index=chunk_index,
        )
        all_chunks.extend(page_chunks)
        chunk_index += len(page_chunks)

    logger.info(
        f"Document '{document_name}' ({document_id}): "
        f"{len(pages)} pages -> {len(all_chunks)} chunks"
    )

    return all_chunks
