"""
Document loaders for supported file types.

Each loader extracts raw text and page-level information from a specific
file format. The architecture is extensible — add a new loader function
and register it in LOADER_REGISTRY.
"""

from pathlib import Path
from typing import Optional

from app.core.logging import get_logger
from app.core.exceptions import DocumentProcessingError, UnsupportedFileTypeError

logger = get_logger(__name__)


# Type alias: list of (page_number, text) tuples
PagedText = list[tuple[Optional[int], str]]


def load_pdf(file_path: Path) -> PagedText:
    """Extract text from a PDF file, preserving page numbers."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(str(file_path))
        pages: PagedText = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                pages.append((page_num + 1, text))

        doc.close()

        if not pages:
            raise DocumentProcessingError(
                f"PDF '{file_path.name}' contains no extractable text"
            )

        logger.info(f"Loaded PDF '{file_path.name}': {len(pages)} pages")
        return pages

    except DocumentProcessingError:
        raise
    except Exception as e:
        raise DocumentProcessingError(f"Failed to read PDF '{file_path.name}': {e}")


def load_docx(file_path: Path) -> PagedText:
    """Extract text from a DOCX file. DOCX has no native page concept."""
    try:
        from docx import Document

        doc = Document(str(file_path))
        paragraphs = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                paragraphs.append(text)

        if not paragraphs:
            raise DocumentProcessingError(
                f"DOCX '{file_path.name}' contains no extractable text"
            )

        # DOCX doesn't have reliable page numbers; return as page=None
        full_text = "\n".join(paragraphs)
        logger.info(
            f"Loaded DOCX '{file_path.name}': {len(paragraphs)} paragraphs"
        )
        return [(None, full_text)]

    except DocumentProcessingError:
        raise
    except Exception as e:
        raise DocumentProcessingError(f"Failed to read DOCX '{file_path.name}': {e}")


def load_txt(file_path: Path) -> PagedText:
    """Load a plain text file."""
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")

        if not text.strip():
            raise DocumentProcessingError(
                f"TXT '{file_path.name}' is empty"
            )

        logger.info(f"Loaded TXT '{file_path.name}': {len(text)} chars")
        return [(None, text)]

    except DocumentProcessingError:
        raise
    except Exception as e:
        raise DocumentProcessingError(f"Failed to read TXT '{file_path.name}': {e}")


def load_markdown(file_path: Path) -> PagedText:
    """
    Load a Markdown file as plain text.

    We preserve the raw markdown so that heading detection in the chunker
    can use markdown heading markers (# ## ###).
    """
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")

        if not text.strip():
            raise DocumentProcessingError(
                f"Markdown '{file_path.name}' is empty"
            )

        logger.info(f"Loaded Markdown '{file_path.name}': {len(text)} chars")
        return [(None, text)]

    except DocumentProcessingError:
        raise
    except Exception as e:
        raise DocumentProcessingError(
            f"Failed to read Markdown '{file_path.name}': {e}"
        )


# Registry mapping file extensions to loader functions
LOADER_REGISTRY: dict[str, callable] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
    ".md": load_markdown,
}


def load_document(file_path: Path, file_type: str) -> PagedText:
    """
    Load a document using the appropriate loader.

    Args:
        file_path: Path to the file on disk.
        file_type: File extension (e.g., '.pdf').

    Returns:
        List of (page_number, text) tuples.
    """
    loader = LOADER_REGISTRY.get(file_type.lower())

    if loader is None:
        raise UnsupportedFileTypeError(
            f"No loader for file type '{file_type}'. "
            f"Supported: {', '.join(sorted(LOADER_REGISTRY.keys()))}"
        )

    return loader(file_path)
