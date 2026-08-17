"""
BM25 keyword search service with persistence.

Maintains a searchable corpus of document chunks using the rank-bm25 library.
The index is persisted to disk as JSON so it survives application restarts.
"""

import json
import re
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import BM25Error

logger = get_logger(__name__)


class BM25Service:
    """
    BM25 keyword search with document management and persistence.

    The corpus is stored as a list of {chunk_id, tokens} records.
    On each modification, the index is rebuilt and persisted to disk.
    """

    def __init__(self):
        self._corpus: list[dict] = []  # [{chunk_id, document_id, tokens, text}]
        self._bm25: Optional[BM25Okapi] = None
        self._persistence_path = settings.bm25_index_dir / "bm25_corpus.json"
        self._load_from_disk()

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + lowercase tokenization."""
        # Remove punctuation, lowercase, split
        text = re.sub(r"[^\w\s]", " ", text.lower())
        tokens = text.split()
        # Filter very short tokens
        return [t for t in tokens if len(t) > 1]

    def _rebuild_index(self) -> None:
        """Rebuild the BM25 index from the current corpus."""
        if not self._corpus:
            self._bm25 = None
            return

        tokenized_corpus = [entry["tokens"] for entry in self._corpus]
        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.debug(f"BM25 index rebuilt with {len(self._corpus)} chunks")

    def _save_to_disk(self) -> None:
        """Persist the corpus to a JSON file."""
        try:
            data = [
                {
                    "chunk_id": entry["chunk_id"],
                    "document_id": entry["document_id"],
                    "tokens": entry["tokens"],
                    "text": entry["text"],
                }
                for entry in self._corpus
            ]
            self._persistence_path.parent.mkdir(parents=True, exist_ok=True)
            self._persistence_path.write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8"
            )
            logger.debug(f"BM25 corpus saved: {len(data)} chunks")
        except Exception as e:
            logger.error(f"Failed to save BM25 corpus: {e}")

    def _load_from_disk(self) -> None:
        """Load the corpus from disk if available."""
        if not self._persistence_path.exists():
            logger.info("No existing BM25 corpus found — starting fresh")
            return

        try:
            data = json.loads(
                self._persistence_path.read_text(encoding="utf-8")
            )
            self._corpus = data
            self._rebuild_index()
            logger.info(f"Loaded BM25 corpus from disk: {len(self._corpus)} chunks")
        except Exception as e:
            logger.warning(f"Failed to load BM25 corpus: {e}. Starting fresh.")
            self._corpus = []
            self._bm25 = None

    def add_chunks(
        self,
        chunk_ids: list[str],
        document_ids: list[str],
        texts: list[str],
    ) -> None:
        """Add chunks to the BM25 index."""
        try:
            for chunk_id, document_id, text in zip(chunk_ids, document_ids, texts):
                tokens = self._tokenize(text)
                self._corpus.append(
                    {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "tokens": tokens,
                        "text": text,
                    }
                )

            self._rebuild_index()
            self._save_to_disk()

            logger.info(f"Added {len(chunk_ids)} chunks to BM25 index")
        except Exception as e:
            raise BM25Error(f"Failed to add chunks to BM25: {e}")

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        """
        Search the BM25 index.

        Returns list of {chunk_id, document_id, text, score, rank} dicts.
        """
        if not self._bm25 or not self._corpus:
            logger.warning("BM25 index is empty — no results")
            return []

        try:
            query_tokens = self._tokenize(query)
            if not query_tokens:
                return []

            scores = self._bm25.get_scores(query_tokens)

            # Get top-k indices sorted by score descending
            scored_indices = sorted(
                enumerate(scores), key=lambda x: x[1], reverse=True
            )[:top_k]

            results = []
            for rank, (idx, score) in enumerate(scored_indices, start=1):
                if score <= 0:
                    continue
                entry = self._corpus[idx]
                results.append(
                    {
                        "chunk_id": entry["chunk_id"],
                        "document_id": entry["document_id"],
                        "text": entry["text"],
                        "score": float(score),
                        "rank": rank,
                    }
                )

            logger.debug(
                f"BM25 search: query='{query[:50]}...' -> {len(results)} results"
            )
            return results

        except Exception as e:
            raise BM25Error(f"BM25 search failed: {e}")

    def delete_document(self, document_id: str) -> int:
        """Remove all chunks for a document from the BM25 index."""
        original_count = len(self._corpus)
        self._corpus = [
            entry
            for entry in self._corpus
            if entry["document_id"] != document_id
        ]
        removed = original_count - len(self._corpus)

        if removed > 0:
            self._rebuild_index()
            self._save_to_disk()

        logger.info(f"Removed {removed} chunks for document '{document_id}' from BM25")
        return removed

    @property
    def corpus_size(self) -> int:
        """Number of chunks in the index."""
        return len(self._corpus)


# Module-level singleton
bm25_service = BM25Service()
