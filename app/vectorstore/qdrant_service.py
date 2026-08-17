"""
Qdrant vector store service.

Handles collection management, vector upsert, search, and deletion.
All metadata is stored as payload alongside vectors.
"""

from datetime import datetime, timezone
from typing import Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import VectorStoreError

logger = get_logger(__name__)


class QdrantService:
    """Manages all Qdrant operations for the RAG pipeline."""

    def __init__(self):
        self._client: Optional[QdrantClient] = None
        self._collection_name = settings.qdrant_collection

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            try:
                self._client = QdrantClient(url=settings.qdrant_url, timeout=30)
                logger.info(f"Connected to Qdrant at {settings.qdrant_url}")
            except Exception as e:
                raise VectorStoreError(f"Failed to connect to Qdrant: {e}")
        return self._client

    def ensure_collection(self, vector_size: int) -> None:
        """Create collection if it doesn't exist."""
        try:
            collections = self.client.get_collections().collections
            exists = any(c.name == self._collection_name for c in collections)

            if not exists:
                self.client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=qmodels.VectorParams(
                        size=vector_size,
                        distance=qmodels.Distance.COSINE,
                    ),
                )
                logger.info(
                    f"Created Qdrant collection '{self._collection_name}' "
                    f"with vector size {vector_size}"
                )
            else:
                logger.info(f"Qdrant collection '{self._collection_name}' already exists")
        except Exception as e:
            raise VectorStoreError(f"Failed to ensure collection: {e}")

    def upsert_chunks(
        self,
        chunk_ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict],
    ) -> None:
        """Insert or update document chunks with vectors and metadata."""
        try:
            points = []
            for chunk_id, vector, payload in zip(chunk_ids, vectors, payloads):
                payload["created_at"] = datetime.now(timezone.utc).isoformat()
                points.append(
                    qmodels.PointStruct(
                        id=self._chunk_id_to_point_id(chunk_id),
                        vector=vector,
                        payload={**payload, "chunk_id": chunk_id},
                    )
                )

            # Batch upsert in groups of 100
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                self.client.upsert(
                    collection_name=self._collection_name,
                    points=batch,
                )

            logger.info(f"Upserted {len(points)} chunks to Qdrant")
        except Exception as e:
            raise VectorStoreError(f"Failed to upsert chunks: {e}")

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        document_filter: Optional[str] = None,
    ) -> list[dict]:
        """Perform dense vector similarity search."""
        try:
            query_filter = None
            if document_filter:
                query_filter = qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="document_id",
                            match=qmodels.MatchValue(value=document_filter),
                        )
                    ]
                )

            results = self.client.search(
                collection_name=self._collection_name,
                query_vector=query_vector,
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            )

            return [
                {
                    "chunk_id": hit.payload.get("chunk_id", ""),
                    "document_id": hit.payload.get("document_id", ""),
                    "document_name": hit.payload.get("document_name", ""),
                    "page": hit.payload.get("page"),
                    "section": hit.payload.get("section"),
                    "text": hit.payload.get("text", ""),
                    "source": hit.payload.get("source", ""),
                    "score": hit.score,
                }
                for hit in results
            ]
        except Exception as e:
            raise VectorStoreError(f"Dense search failed: {e}")

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks for a given document. Returns count deleted."""
        try:
            # First count how many chunks belong to this document
            count_result = self.client.count(
                collection_name=self._collection_name,
                count_filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="document_id",
                            match=qmodels.MatchValue(value=document_id),
                        )
                    ]
                ),
            )
            count = count_result.count

            # Delete by filter
            self.client.delete(
                collection_name=self._collection_name,
                points_selector=qmodels.FilterSelector(
                    filter=qmodels.Filter(
                        must=[
                            qmodels.FieldCondition(
                                key="document_id",
                                match=qmodels.MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
            )

            logger.info(f"Deleted {count} chunks for document '{document_id}'")
            return count
        except Exception as e:
            raise VectorStoreError(f"Failed to delete document: {e}")

    def get_document_chunks(self, document_id: str) -> list[dict]:
        """Retrieve all chunks for a specific document."""
        try:
            results, _ = self.client.scroll(
                collection_name=self._collection_name,
                scroll_filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="document_id",
                            match=qmodels.MatchValue(value=document_id),
                        )
                    ]
                ),
                limit=10000,
                with_payload=True,
                with_vectors=False,
            )

            return [
                {
                    "chunk_id": point.payload.get("chunk_id", ""),
                    "document_id": point.payload.get("document_id", ""),
                    "document_name": point.payload.get("document_name", ""),
                    "page": point.payload.get("page"),
                    "section": point.payload.get("section"),
                    "text": point.payload.get("text", ""),
                    "source": point.payload.get("source", ""),
                }
                for point in results
            ]
        except Exception as e:
            raise VectorStoreError(f"Failed to retrieve document chunks: {e}")

    def is_healthy(self) -> bool:
        """Check if Qdrant is reachable."""
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    @staticmethod
    def _chunk_id_to_point_id(chunk_id: str) -> str:
        """Convert a chunk_id string to a deterministic UUID-like point ID.

        Qdrant expects either an integer or a UUID string as point id.
        We use a hash-based UUID5 for deterministic mapping.
        """
        import uuid
        namespace = uuid.UUID("12345678-1234-5678-1234-567812345678")
        return str(uuid.uuid5(namespace, chunk_id))


# Module-level singleton
qdrant_service = QdrantService()
