"""Document storage: originals on disk, chunks and embeddings in Chroma."""
from __future__ import annotations

import hashlib
import re
import shutil
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import chromadb

from app.chunking import chunk_text
from app.config import Settings
from app.loaders import load_document
from app.rerank import Reranker, make_reranker
from app.search import BM25Index, reciprocal_rank_fusion


class Embedder(Protocol):
    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]: ...


class EmptyDocument(ValueError):
    """No text could be extracted, e.g. a scanned PDF without a text layer."""


@dataclass
class DocumentInfo:
    doc_id: str
    filename: str
    chunks: int
    uploaded_at: str
    size_bytes: int
    status: str = "stored"  # stored | added | replaced | unchanged

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Hit:
    text: str
    doc_id: str
    filename: str
    location: str
    chunk_index: int
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


def _safe_filename(name: str) -> str:
    name = Path(name).name  # drop any directory parts
    name = re.sub(r"[^\w.\- ()]+", "_", name).strip() or "document"
    return name[:200]


def _collection_name(base: str, embed_model: str) -> str:
    # One collection per embedding model: vectors from different models are not comparable.
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", embed_model).strip("-").lower()
    return f"{base}-{slug}"[:60]


class DocumentStore:
    def __init__(self, settings: Settings, embedder: Embedder, client=None, reranker: Reranker | None | str = "auto"):
        self.settings = settings
        self.embedder = embedder
        # "auto" builds the reranker from settings; tests pass None or a fake.
        self.reranker = make_reranker(settings) if reranker == "auto" else reranker
        settings.db_dir.mkdir(parents=True, exist_ok=True)
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.client = client or chromadb.PersistentClient(path=str(settings.db_dir))
        self.collection = self.client.get_or_create_collection(
            name=_collection_name(settings.collection_name, settings.embed_model),
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
        self._lock = threading.Lock()
        # Keyword index and chunk texts, built on the first search and dropped whenever the index changes.
        self._keyword: tuple[BM25Index, dict[str, tuple[str, dict]]] | None = None

    # -- reading ------------------------------------------------------------

    def count_chunks(self) -> int:
        return self.collection.count()

    def list_documents(self) -> list[DocumentInfo]:
        metadatas = self.collection.get(include=["metadatas"])["metadatas"] or []
        docs: dict[str, DocumentInfo] = {}
        for meta in metadatas:
            info = docs.get(meta["doc_id"])
            if info is None:
                docs[meta["doc_id"]] = DocumentInfo(
                    doc_id=meta["doc_id"],
                    filename=meta["filename"],
                    chunks=1,
                    uploaded_at=meta.get("uploaded_at", ""),
                    size_bytes=int(meta.get("size_bytes", 0)),
                )
            else:
                info.chunks += 1
        return sorted(docs.values(), key=lambda d: d.uploaded_at, reverse=True)

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        return next((d for d in self.list_documents() if d.doc_id == doc_id), None)

    def original_path(self, doc_id: str) -> Path | None:
        folder = self.settings.uploads_dir / doc_id
        files = list(folder.iterdir()) if folder.is_dir() else []
        return files[0] if files else None

    def _find_by_filename(self, filename: str) -> list[str]:
        result = self.collection.get(where={"filename": filename}, include=["metadatas"])
        return sorted({m["doc_id"] for m in result["metadatas"] or []})

    def _keyword_index(self) -> tuple[BM25Index, dict[str, tuple[str, dict]]]:
        keyword = self._keyword
        if keyword is None:
            with self._lock:
                if self._keyword is None:
                    result = self.collection.get(include=["documents", "metadatas"])
                    ids, texts, metas = result["ids"], result["documents"] or [], result["metadatas"] or []
                    index = BM25Index(ids, texts, [m["doc_id"] for m in metas])
                    self._keyword = (index, {i: (t, m) for i, t, m in zip(ids, texts, metas)})
                keyword = self._keyword
        return keyword

    def search(self, query: str, top_k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        """Find the passages that best answer ``query``.

        1. Vector search (meaning) and, if enabled, BM25 keyword search (exact words) each
           return ``settings.candidates`` passages.
        2. The two lists are merged with reciprocal rank fusion.
        3. If a reranker is available, it re-scores the merged candidates.
        The best ``top_k`` are returned. ``Hit.score`` is the score of the last step used.
        """
        total = self.collection.count()
        if total == 0 or not query.strip():
            return []
        where = None
        if doc_ids:
            where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": list(doc_ids)}}
        hybrid = self.settings.hybrid_search
        pool = max(top_k, self.settings.candidates) if (hybrid or self.reranker) else top_k

        [vector] = self.embedder.embed([query], kind="query")
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=min(pool, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        chunks: dict[str, tuple[str, dict]] = {}
        ranked: list[tuple[str, float]] = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            chunks[chunk_id] = (text, meta)
            ranked.append((chunk_id, 1.0 - float(distance)))

        if hybrid:
            index, all_chunks = self._keyword_index()
            keyword_ids = [chunk_id for chunk_id, _ in index.search(query, pool, doc_ids)]
            for chunk_id in keyword_ids:
                if chunk_id not in chunks and chunk_id in all_chunks:
                    chunks[chunk_id] = all_chunks[chunk_id]
            ranked = reciprocal_rank_fusion([[i for i, _ in ranked], keyword_ids])
            ranked = [(i, s) for i, s in ranked if i in chunks][:pool]

        if self.reranker and len(ranked) > 1:
            scores = self.reranker.score(query, [chunks[i][0] for i, _ in ranked])
            if scores is not None:
                ranked = sorted(zip([i for i, _ in ranked], scores), key=lambda item: item[1], reverse=True)

        hits = []
        for chunk_id, score in ranked[:top_k]:
            text, meta = chunks[chunk_id]
            hits.append(Hit(
                text=text,
                doc_id=meta["doc_id"],
                filename=meta["filename"],
                location=meta.get("location", ""),
                chunk_index=int(meta["chunk_index"]),
                score=round(float(score), 4),
            ))
        return hits

    # -- writing ------------------------------------------------------------

    def add_document(self, filename: str, data: bytes) -> DocumentInfo:
        """Index a file. A file with the same name but new content replaces the old one."""
        filename = _safe_filename(filename)
        content_hash = hashlib.sha256(data).hexdigest()
        doc_id = hashlib.sha256(f"{filename}\0{content_hash}".encode()).hexdigest()[:16]

        with self._lock:
            previous = self._find_by_filename(filename)
            if doc_id in previous:
                info = self.get_document(doc_id)
                info.status = "unchanged"
                return info

            sections = load_document(filename, data)
            texts, metadatas = [], []
            uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for section in sections:
                for piece in chunk_text(section.text, self.settings.chunk_size, self.settings.chunk_overlap):
                    metadatas.append({
                        "doc_id": doc_id,
                        "filename": filename,
                        "location": section.location,
                        "chunk_index": len(texts),
                        "uploaded_at": uploaded_at,
                        "size_bytes": len(data),
                        "content_hash": content_hash,
                    })
                    texts.append(piece)
            if not texts:
                raise EmptyDocument(
                    f"No text could be read from {filename}. If it is a scanned PDF, it needs OCR first."
                )

            # Embed before deleting anything, so a failure leaves the old version intact.
            vectors = self.embedder.embed(texts, kind="document")
            for old_id in previous:
                self._delete_unlocked(old_id)
            self.collection.add(
                ids=[f"{doc_id}:{i}" for i in range(len(texts))],
                documents=texts,
                embeddings=vectors,
                metadatas=metadatas,
            )
            self._keyword = None
            folder = self.settings.uploads_dir / doc_id
            folder.mkdir(parents=True, exist_ok=True)
            (folder / filename).write_bytes(data)

        return DocumentInfo(
            doc_id=doc_id,
            filename=filename,
            chunks=len(texts),
            uploaded_at=uploaded_at,
            size_bytes=len(data),
            status="replaced" if previous else "added",
        )

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            return self._delete_unlocked(doc_id)

    def _delete_unlocked(self, doc_id: str) -> bool:
        existing = self.collection.get(where={"doc_id": doc_id}, include=[])["ids"]
        if existing:
            self.collection.delete(ids=existing)
            self._keyword = None
        folder = self.settings.uploads_dir / doc_id
        if folder.is_dir():
            shutil.rmtree(folder)
        return bool(existing)
