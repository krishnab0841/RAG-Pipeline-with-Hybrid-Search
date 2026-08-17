"""
Core configuration module.

Loads all settings from environment variables with sensible defaults.
All model names, URLs, and retrieval parameters are configurable here.
"""

from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- Project Paths ---
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
    )

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "company_documents"

    # --- Ollama ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # --- Embedding Model ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # --- Reranker Model ---
    reranker_model: str = "BAAI/bge-reranker-base"

    # --- Retrieval ---
    dense_top_k: int = 20
    bm25_top_k: int = 20
    rrf_k: int = 60
    rerank_top_k: int = 5

    # --- Reranker Confidence Threshold ---
    reranker_threshold: float = 0.15

    # --- Chunking ---
    chunk_size: int = 800
    chunk_overlap: int = 100

    # --- Upload Limits ---
    max_upload_size_mb: int = 50

    # --- Logging ---
    log_level: str = "INFO"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def uploads_dir(self) -> Path:
        path = self.data_dir / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def processed_dir(self) -> Path:
        path = self.data_dir / "processed"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def bm25_index_dir(self) -> Path:
        path = self.data_dir / "bm25_index"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }


# Singleton settings instance
settings = Settings()
