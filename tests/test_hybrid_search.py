import pytest
from app.retrieval.rrf import reciprocal_rank_fusion

def test_reciprocal_rank_fusion():
    # Dense results (chunk, score)
    # c1 is rank 1, c2 is rank 2
    dense_results = [
        {"chunk_id": "c1", "score": 0.9, "text": "text1"},
        {"chunk_id": "c2", "score": 0.8, "text": "text2"}
    ]
    
    # BM25 results (chunk, score)
    # c2 is rank 1, c3 is rank 2
    bm25_results = [
        {"chunk_id": "c2", "score": 10.5, "text": "text2"},
        {"chunk_id": "c3", "score": 8.2, "text": "text3"}
    ]
    
    # RRF (k=60)
    # c1 score: 1/(60+1) = 1/61 = 0.01639
    # c2 score: 1/(60+2) [dense] + 1/(60+1) [bm25] = 1/62 + 1/61 = 0.01612 + 0.01639 = 0.0325
    # c3 score: 1/(60+2) [bm25] = 1/62 = 0.01612
    # So ranking should be c2, c1, c3
    
    fused = reciprocal_rank_fusion([dense_results, bm25_results], k=60)
    
    assert len(fused) == 3
    assert fused[0]["chunk_id"] == "c2"
    assert fused[1]["chunk_id"] == "c1"
    assert fused[2]["chunk_id"] == "c3"
    
    # Check that metadata is preserved
    assert fused[0]["text"] == "text2"
