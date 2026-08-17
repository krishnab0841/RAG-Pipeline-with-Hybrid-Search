import pytest
from app.citations.citation_verifier import citation_verifier
from app.schemas.query import CitationSource

def test_citation_verification_success():
    citations = [
        CitationSource(
            citation_id=1,
            chunk_id="c1",
            document_name="policy.pdf",
            page=None,
            section=None,
            text_snippet="Remote work policy excerpt"
        )
    ]
    
    retrieved_chunks = [
        {
            "chunk_id": "c1",
            "document_name": "policy.pdf",
            "document_id": "d1",
            "text": "Here is the remote work policy: employees can work from home."
        }
    ]
    
    answer = "Employees can work from home. [1]"
    
    verified, issues = citation_verifier.verify(answer, citations, retrieved_chunks)
    assert verified is True
    assert len(issues) == 0

def test_citation_verification_failure_wrong_chunk():
    citations = [
        CitationSource(
            citation_id=1,
            chunk_id="c2",  # Not in retrieved
            document_name="policy.pdf",
            page=None,
            section=None,
            text_snippet="Some text"
        )
    ]
    
    retrieved_chunks = [
        {
            "chunk_id": "c1",
            "document_name": "policy.pdf",
            "document_id": "d1",
            "text": "Here is the remote work policy: employees can work from home."
        }
    ]
    
    answer = "Employees can work from home. [1]"
    
    verified, issues = citation_verifier.verify(answer, citations, retrieved_chunks)
    assert verified is False
    assert len(issues) > 0
