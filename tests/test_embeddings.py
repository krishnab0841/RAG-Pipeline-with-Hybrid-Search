import pytest
from app.embeddings.embedding_service import EmbeddingService

def test_embedding_generation():
    service = EmbeddingService()
    
    text = "This is a test sentence."
    embedding = service.embed_query(text)
    
    assert isinstance(embedding, list)
    assert len(embedding) > 0  # Dimension depends on the configured model
    assert isinstance(embedding[0], float)

def test_batch_embedding_generation():
    service = EmbeddingService()
    
    texts = ["First sentence.", "Second sentence.", "Third sentence."]
    embeddings = service.embed_texts(texts)
    
    assert isinstance(embeddings, list)
    assert len(embeddings) == 3
    assert len(embeddings[0]) > 0
