import pytest
import os
from unittest.mock import patch
from app.retrieval.bm25_retriever import BM25Service
from app.schemas.documents import DocumentChunk

@patch('app.retrieval.bm25_retriever.settings')
def test_bm25_indexing_and_retrieval(mock_settings, tmp_path):
    mock_settings.bm25_index_dir = tmp_path
    
    retriever = BM25Service()
    
    chunk_ids = ["c1", "c2", "c3"]
    document_ids = ["d1", "d1", "d2"]
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is fascinating.",
        "The quick red fox is very fast."
    ]
    
    retriever.add_chunks(chunk_ids, document_ids, texts)
    
    # Test retrieval
    results = retriever.search("quick fox", top_k=2)
    assert len(results) == 2
    
    # Results should be ordered by score
    assert results[0]["chunk_id"] in ["c1", "c3"]
    assert results[1]["chunk_id"] in ["c1", "c3"]

@patch('app.retrieval.bm25_retriever.settings')
def test_bm25_deletion(mock_settings, tmp_path):
    """Test that deletion removes chunks and the deleted doc is no longer retrievable."""
    mock_settings.bm25_index_dir = tmp_path
    retriever = BM25Service()
    
    # Start with 4 docs so BM25 IDF works after deleting one (needs 3+ docs)
    chunk_ids = ["c1", "c2", "c3", "c4"]
    document_ids = ["d1", "d2", "d3", "d4"]
    texts = [
        "Python is a great language for data science",
        "Java is widely used in enterprise applications",
        "Rust provides memory safety guarantees",
        "Go is excellent for concurrent programming"
    ]
    
    retriever.add_chunks(chunk_ids, document_ids, texts)
    assert retriever.corpus_size == 4
    
    removed = retriever.delete_document("d1")
    assert removed == 1
    assert retriever.corpus_size == 3
    
    # Verify the deleted document's chunk is no longer in the corpus
    remaining_doc_ids = [entry["document_id"] for entry in retriever._corpus]
    assert "d1" not in remaining_doc_ids
    assert "d2" in remaining_doc_ids
    
    # Search for a term unique to d2
    results = retriever.search("enterprise applications", top_k=5)
    assert len(results) >= 1
    assert results[0]["document_id"] == "d2"
