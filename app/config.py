"""Settings for the document RAG app.

Every value can be overridden with an environment variable of the same name,
so the code never needs editing to change the model or folders.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # Where uploaded originals and the vector database are kept.
    data_dir: Path = field(default_factory=lambda: Path(_env("RAG_DATA_DIR", str(BASE_DIR / "data"))))
    db_dir: Path = field(default_factory=lambda: Path(_env("RAG_DB_DIR", str(BASE_DIR / "vectorstore"))))
    collection_name: str = field(default_factory=lambda: _env("RAG_COLLECTION", "documents"))

    # Ollama runtime and models.
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434").rstrip("/"))
    chat_model: str = field(default_factory=lambda: _env("RAG_CHAT_MODEL", "qwen2.5:3b"))
    embed_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", "nomic-embed-text"))
    temperature: float = field(default_factory=lambda: float(_env("RAG_TEMPERATURE", "0.2")))
    max_answer_tokens: int = field(default_factory=lambda: int(_env("RAG_MAX_ANSWER_TOKENS", "700")))
    request_timeout: float = field(default_factory=lambda: float(_env("RAG_TIMEOUT", "180")))

    # Chunking and retrieval.
    chunk_size: int = field(default_factory=lambda: int(_env("RAG_CHUNK_SIZE", "900")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("RAG_CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "5")))
    history_turns: int = field(default_factory=lambda: int(_env("RAG_HISTORY_TURNS", "6")))

    # Uploads.
    max_upload_mb: int = field(default_factory=lambda: int(_env("RAG_MAX_UPLOAD_MB", "50")))

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"


def get_settings() -> Settings:
    return Settings()
