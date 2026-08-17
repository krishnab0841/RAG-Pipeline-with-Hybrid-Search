"""
Central RAG pipeline.

Orchestrates the entire flow:
- Document ingestion: parse → chunk → embed → store
- Query: hybrid retrieve → rerank → generate → cite → verify
"""

import time
from pathlib import Path

from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import (
    DocumentProcessingError,
    EmptyDocumentError,
    LLMError,
)
from app.ingestion.parser import parse_document
from app.ingestion.chunker import chunk_document
from app.embeddings.embedding_service import embedding_service
from app.vectorstore.qdrant_service import qdrant_service
from app.retrieval.bm25_retriever import bm25_service
from app.retrieval.hybrid_retriever import hybrid_retriever
from app.retrieval.reranker import reranker_service
from app.llm.ollama_client import ollama_client
from app.llm.prompts import SYSTEM_PROMPT, build_context_prompt
from app.citations.citation_generator import extract_citations
from app.citations.citation_verifier import citation_verifier
from app.schemas.query import QueryResponse, RetrievalInfo

logger = get_logger(__name__)

# The "I don't know" answer the LLM should produce
NO_ANSWER = "I couldn't find enough information in the provided documents to answer this question."


class RAGPipeline:
    """Orchestrates document ingestion and query answering."""

    # ─── INGESTION ────────────────────────────────────────────

    async def ingest_document(
        self,
        document_id: str,
        document_name: str,
        file_path: Path,
        file_type: str,
    ) -> int:
        """
        Ingest a document through the full pipeline.

        Steps:
        1. Parse and clean the document
        2. Chunk the text
        3. Generate embeddings
        4. Store in Qdrant
        5. Add to BM25 index

        Returns:
            Number of chunks created.
        """
        start_time = time.time()

        # Step 1: Parse
        logger.info(f"Ingesting '{document_name}' ({document_id})")
        pages = parse_document(file_path, file_type)

        if not pages:
            raise EmptyDocumentError(
                f"Document '{document_name}' produced no text after parsing"
            )

        # Step 2: Chunk
        chunks = chunk_document(pages, document_id, document_name)

        if not chunks:
            raise EmptyDocumentError(
                f"Document '{document_name}' produced no chunks"
            )

        # Step 3: Generate embeddings
        chunk_texts = [chunk.text for chunk in chunks]
        vectors = embedding_service.embed_texts(chunk_texts, batch_size=32)

        # Step 4: Ensure Qdrant collection exists and store vectors
        qdrant_service.ensure_collection(vector_size=embedding_service.vector_size)

        chunk_ids = [chunk.chunk_id for chunk in chunks]
        payloads = [
            {
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                "page": chunk.page,
                "section": chunk.section,
                "text": chunk.text,
                "source": chunk.source,
            }
            for chunk in chunks
        ]

        qdrant_service.upsert_chunks(chunk_ids, vectors, payloads)

        # Step 5: Add to BM25 index
        document_ids = [chunk.document_id for chunk in chunks]
        bm25_service.add_chunks(chunk_ids, document_ids, chunk_texts)

        elapsed = time.time() - start_time
        logger.info(
            f"Ingestion complete: '{document_name}' -> "
            f"{len(chunks)} chunks in {elapsed:.1f}s"
        )

        return len(chunks)

    # ─── DELETION ─────────────────────────────────────────────

    async def delete_document(self, document_id: str) -> None:
        """Delete all data for a document from Qdrant and BM25."""
        qdrant_service.delete_document(document_id)
        bm25_service.delete_document(document_id)
        logger.info(f"Deleted all data for document '{document_id}'")

    # ─── QUERY ────────────────────────────────────────────────

    async def query(
        self,
        question: str,
        top_k: int = 5,
    ) -> QueryResponse:
        """
        Answer a question using the full RAG pipeline.

        Steps:
        1. Hybrid retrieval (dense + BM25 + RRF)
        2. Cross-encoder reranking
        3. Build context prompt
        4. Generate answer with Ollama
        5. Extract and verify citations
        """
        start_time = time.time()
        logger.info(f"Query: '{question[:100]}...'")

        # Step 1: Hybrid retrieval
        hybrid_results, dense_count, bm25_count = hybrid_retriever.search(question)

        if not hybrid_results:
            logger.info("No retrieval results — returning no-answer")
            return QueryResponse(
                answer=NO_ANSWER,
                grounded=False,
                citation_verified=True,
                citations=[],
                retrieval=RetrievalInfo(
                    dense_results=0,
                    bm25_results=0,
                    hybrid_results=0,
                    reranked_results=0,
                ),
            )

        hybrid_count = len(hybrid_results)

        # Step 2: Reranking
        reranked = reranker_service.rerank(
            query=question,
            candidates=hybrid_results,
            top_k=top_k,
        )

        # Check if any results pass the threshold
        if not reranked:
            logger.info("No results above reranker threshold — returning no-answer")
            top_score = (
                hybrid_results[0].get("rrf_score", 0) if hybrid_results else None
            )
            return QueryResponse(
                answer=NO_ANSWER,
                grounded=False,
                citation_verified=True,
                citations=[],
                retrieval=RetrievalInfo(
                    dense_results=dense_count,
                    bm25_results=bm25_count,
                    hybrid_results=hybrid_count,
                    reranked_results=0,
                    top_reranker_score=top_score,
                ),
            )

        top_reranker_score = reranked[0].get("reranker_score")

        # Step 3: Build context prompt
        context_prompt = build_context_prompt(question, reranked)

        # Step 4: Generate answer
        try:
            answer = await ollama_client.generate(
                prompt=context_prompt,
                system_prompt=SYSTEM_PROMPT,
                temperature=0.1,
            )
        except LLMError as e:
            logger.error(f"LLM generation failed: {e.message}")
            raise

        # Step 5: Determine if the answer is grounded
        is_no_answer = _is_refusal(answer)
        grounded = not is_no_answer

        # Step 6: Extract citations
        citations = extract_citations(answer, reranked)

        # Step 7: Verify citations
        citation_verified, issues = citation_verifier.verify(
            answer=answer,
            citations=citations,
            retrieved_chunks=reranked,
        )

        elapsed = time.time() - start_time
        logger.info(
            f"Query answered in {elapsed:.1f}s: "
            f"grounded={grounded}, citations={len(citations)}, "
            f"verified={citation_verified}"
        )

        return QueryResponse(
            answer=answer,
            grounded=grounded,
            citation_verified=citation_verified,
            citations=citations,
            retrieval=RetrievalInfo(
                dense_results=dense_count,
                bm25_results=bm25_count,
                hybrid_results=hybrid_count,
                reranked_results=len(reranked),
                top_reranker_score=top_reranker_score,
            ),
        )


def _is_refusal(answer: str) -> bool:
    """Check if the LLM's answer is a refusal / 'I don't know' response."""
    refusal_phrases = [
        "couldn't find enough information",
        "could not find enough information",
        "not enough information",
        "no relevant information",
        "cannot find",
        "unable to find",
        "not mentioned in",
        "not covered in",
        "don't have enough information",
        "do not have enough information",
        "no information available",
    ]
    answer_lower = answer.lower()
    return any(phrase in answer_lower for phrase in refusal_phrases)


# Module-level singleton
rag_pipeline = RAGPipeline()
