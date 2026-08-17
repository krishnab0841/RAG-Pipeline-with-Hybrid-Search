"""
Local embedding service using Sentence Transformers.

Loads the embedding model once and reuses it for all requests.
Supports batched encoding for efficient document ingestion.
"""

from typing import Optional
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import EmbeddingError

logger = get_logger(__name__)


class EmbeddingService:
    """Generates dense embeddings using a local Sentence Transformers model."""

    def __init__(self):
        self._model: Optional[SentenceTransformer] = None
        self._model_name = settings.embedding_model
        self._vector_size: Optional[int] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the embedding model on first use."""
        if self._model is None:
            try:
                logger.info(f"Loading embedding model: {self._model_name}")
                self._model = SentenceTransformer(self._model_name)
                self._vector_size = self._model.get_sentence_embedding_dimension()
                logger.info(
                    f"Embedding model loaded: {self._model_name} "
                    f"(dim={self._vector_size})"
                )
            except Exception as e:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self._model_name}': {e}"
                )
        return self._model

    @property
    def vector_size(self) -> int:
        """Get the embedding dimension size."""
        if self._vector_size is None:
            _ = self.model  # Force model load
        return self._vector_size

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> list[list[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.
            batch_size: Number of texts to process per batch.
            show_progress: Whether to show a progress bar.

        Returns:
            List of embedding vectors (as lists of floats).
        """
        if not texts:
            return []

        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=True,  # Cosine similarity works better normalized
            )

            # Convert numpy arrays to lists
            result = [emb.tolist() for emb in embeddings]

            logger.debug(f"Generated {len(result)} embeddings (batch_size={batch_size})")
            return result

        except Exception as e:
            raise EmbeddingError(f"Embedding generation failed: {e}")

    def embed_query(self, query: str) -> list[float]:
        """
        Generate an embedding for a single query.

        For BGE models, the query should be prefixed with "Represent this sentence:"
        but SentenceTransformers handles this automatically for known models.
        """
        if not query.strip():
            raise EmbeddingError("Cannot embed empty query")

        try:
            embedding = self.model.encode(
                query,
                normalize_embeddings=True,
            )
            return embedding.tolist()

        except Exception as e:
            raise EmbeddingError(f"Query embedding failed: {e}")


# Module-level singleton — model loaded once, reused across requests
embedding_service = EmbeddingService()
