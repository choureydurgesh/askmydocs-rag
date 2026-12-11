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
    def __init__(self, settings: Settings, embedder: Embedder, client=None):
        self.settings = settings
        self.embedder = embedder
        settings.db_dir.mkdir(parents=True, exist_ok=True)
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.client = client or chromadb.PersistentClient(path=str(settings.db_dir))
        self.collection = self.client.get_or_create_collection(
            name=_collection_name(settings.collection_name, settings.embed_model),
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
        self._lock = threading.Lock()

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

    def search(self, query: str, top_k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        total = self.collection.count()
        if total == 0 or not query.strip():
            return []
        where = None
        if doc_ids:
            where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": list(doc_ids)}}
        [vector] = self.embedder.embed([query], kind="query")
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
            hits.append(Hit(
                text=text,
                doc_id=meta["doc_id"],
                filename=meta["filename"],
                location=meta.get("location", ""),
                chunk_index=int(meta["chunk_index"]),
                score=round(1.0 - float(distance), 4),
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
        folder = self.settings.uploads_dir / doc_id
        if folder.is_dir():
            shutil.rmtree(folder)
        return bool(existing)
