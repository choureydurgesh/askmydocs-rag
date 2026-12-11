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


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "true" if default else "false").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # Where uploaded originals and the vector database are kept.
    data_dir: Path = field(default_factory=lambda: Path(_env("RAG_DATA_DIR", str(BASE_DIR / "data"))))
    db_dir: Path = field(default_factory=lambda: Path(_env("RAG_DB_DIR", str(BASE_DIR / "vectorstore"))))
    collection_name: str = field(default_factory=lambda: _env("RAG_COLLECTION", "documents"))

    # Ollama runtime and models.
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434").rstrip("/"))
    chat_model: str = field(default_factory=lambda: _env("RAG_CHAT_MODEL", "qwen3.5:4b"))
    embed_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", "qwen3-embedding:0.6b"))
    temperature: float = field(default_factory=lambda: float(_env("RAG_TEMPERATURE", "0.2")))
    max_answer_tokens: int = field(default_factory=lambda: int(_env("RAG_MAX_ANSWER_TOKENS", "700")))
    request_timeout: float = field(default_factory=lambda: float(_env("RAG_TIMEOUT", "180")))
    # Context window for answers. Ollama's default can be smaller than sources + history,
    # and it then cuts the prompt silently.
    num_ctx: int = field(default_factory=lambda: int(_env("RAG_NUM_CTX", "8192")))
    # How long Ollama keeps the models loaded between questions (Ollama duration, e.g. "30m", "-1").
    keep_alive: str = field(default_factory=lambda: _env("RAG_KEEP_ALIVE", "30m"))
    # Reasoning ("thinking") mode of models such as qwen3.5. Off is much faster and fine for RAG.
    think: bool = field(default_factory=lambda: _env_bool("RAG_THINK", False))

    # Chunking and retrieval.
    chunk_size: int = field(default_factory=lambda: int(_env("RAG_CHUNK_SIZE", "900")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("RAG_CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "5")))
    history_turns: int = field(default_factory=lambda: int(_env("RAG_HISTORY_TURNS", "6")))
    # Hybrid search: combine keyword (BM25) and vector results. Helps with names, numbers and codes.
    hybrid_search: bool = field(default_factory=lambda: _env_bool("RAG_HYBRID", True))
    # Passages each search method returns before fusing and reranking.
    candidates: int = field(default_factory=lambda: int(_env("RAG_CANDIDATES", "25")))
    # Cross-encoder reranker (Hugging Face id or local path). Used only when sentence-transformers
    # is installed (requirements-rerank.txt). Set to "off" to disable.
    rerank_model: str = field(default_factory=lambda: _env("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"))

    # Uploads.
    max_upload_mb: int = field(default_factory=lambda: int(_env("RAG_MAX_UPLOAD_MB", "50")))

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"


def get_settings() -> Settings:
    return Settings()
