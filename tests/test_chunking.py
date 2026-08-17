import pytest
from app.ingestion.chunker import chunk_text, chunk_document
from app.schemas.documents import DocumentChunk

def test_structure_aware_chunking():
    text = "This is a heading. This is a very long paragraph that goes on for a bit and will eventually be split if it exceeds the chunk size. " * 10
    
    chunks = chunk_text(
        text=text,
        document_id="doc_1",
        document_name="test.txt",
        chunk_size=20,
        chunk_overlap=5
    )
    
    assert len(chunks) > 1
    assert chunks[0].document_id == "doc_1"
    assert chunks[0].chunk_id.startswith("doc_1_chunk_")
    
    # Check overlap (roughly)
    # The end of chunk 0 and start of chunk 1 should share some words
    words1 = set(chunks[0].text.split())
    words2 = set(chunks[1].text.split())
    overlap = words1.intersection(words2)
    assert len(overlap) > 0

def test_chunking_preserves_metadata():
    text = "Some short text."
    chunks = chunk_text(
        text=text,
        document_id="doc_2",
        document_name="meta.pdf",
        page_number=5,
        chunk_size=500,
        chunk_overlap=50
    )
    
    assert len(chunks) == 1
    assert chunks[0].page == 5
    assert chunks[0].document_name == "meta.pdf"
