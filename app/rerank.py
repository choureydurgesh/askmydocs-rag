"""Optional cross-encoder reranking of retrieved passages.

A cross-encoder reads the question and a passage together and scores how well
the passage answers it. That is slower than vector search, so it only scores
the few dozen candidates that search returned, and keeps the best ones.

It needs ``sentence-transformers`` (see requirements-rerank.txt). Without it,
or with ``RAG_RERANK_MODEL=off``, search results are used as they are.
"""
from __future__ import annotations

import logging
import threading
from typing import Protocol

from app.config import Settings

log = logging.getLogger("rag")


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float] | None: ...


class CrossEncoderReranker:
    """Loads the model on first use, so the server starts fast. If loading fails, reranking turns off."""

    def __init__(self, model_name: str, max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length
        self._model = None
        self._failed = False
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None and not self._failed:
                try:
                    from sentence_transformers import CrossEncoder

                    log.info("Loading reranker %s", self.model_name)
                    self._model = CrossEncoder(self.model_name, max_length=self.max_length)
                except Exception:
                    log.exception("Could not load reranker %s; continuing without reranking", self.model_name)
                    self._failed = True
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float] | None:
        """Return one relevance score per text, or None when the reranker is unavailable."""
        model = self._load()
        if model is None or not texts:
            return None
        scores = model.predict([(query, text) for text in texts], batch_size=16, show_progress_bar=False)
        return [float(s) for s in scores]


def make_reranker(settings: Settings) -> Reranker | None:
    name = settings.rerank_model.strip()
    if not name or name.lower() in ("off", "none", "false", "0"):
        return None
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        log.info("sentence-transformers is not installed; reranking is off (see requirements-rerank.txt)")
        return None
    return CrossEncoderReranker(name)
