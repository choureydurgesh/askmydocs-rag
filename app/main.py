"""FastAPI server: document upload, chat API and the web chat page."""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.loaders import SUPPORTED_EXTENSIONS, UnsupportedFileType
from app.ollama import OllamaClient, OllamaError
from app.rag import RagService, Turn
from app.store import DocumentStore, EmptyDocument

log = logging.getLogger("rag")
STATIC_DIR = Path(__file__).parent / "static"


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = []
    doc_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    stream: bool = True


def create_app(settings: Settings | None = None, store: DocumentStore | None = None,
               llm: OllamaClient | None = None) -> FastAPI:
    """Build the app. Tests pass their own store and LLM; normally both are created at startup."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = llm or OllamaClient(settings)
        app.state.llm = client
        app.state.store = store or DocumentStore(settings, client)
        app.state.rag = RagService(settings, app.state.store, client)
        uploads = settings.uploads_dir
        if app.state.store.count_chunks() == 0 and uploads.is_dir() and any(uploads.iterdir()):
            log.warning("The index for %s is empty but earlier uploads exist. Run `python scripts/ingest.py "
                        "--reindex` to index them with this embedding model.", settings.embed_model)
        yield

    app = FastAPI(title="AskMyDocs", version="0.2.0", lifespan=lifespan)

    def services(request: Request) -> tuple[DocumentStore, RagService, OllamaClient]:
        state = request.app.state
        return state.store, state.rag, state.llm

    # -- pages and status -----------------------------------------------------

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health(request: Request):
        store, _, llm = services(request)
        return {
            "status": "ok",
            "documents": len(store.list_documents()),
            "chunks": store.count_chunks(),
            "chat_model": settings.chat_model,
            "embed_model": settings.embed_model,
            "hybrid_search": settings.hybrid_search,
            "reranker": getattr(store.reranker, "model_name", None),
            "ollama": llm.status(),
            "supported_extensions": SUPPORTED_EXTENSIONS,
            "max_upload_mb": settings.max_upload_mb,
        }

    # -- documents ------------------------------------------------------------

    @app.get("/api/documents")
    def list_documents(request: Request):
        store, _, _ = services(request)
        return [d.to_dict() for d in store.list_documents()]

    @app.post("/api/documents")
    def upload_documents(request: Request, files: list[UploadFile] = File(...)):
        store, _, _ = services(request)
        limit = settings.max_upload_mb * 1024 * 1024
        results = []
        for upload in files:
            name = upload.filename or "document"
            try:
                data = upload.file.read(limit + 1)
                if len(data) > limit:
                    raise ValueError(f"{name} is larger than {settings.max_upload_mb} MB.")
                if not data:
                    raise ValueError(f"{name} is empty.")
                info = store.add_document(name, data)
                results.append({"filename": name, "ok": True, "document": info.to_dict()})
            except (UnsupportedFileType, EmptyDocument, ValueError, OllamaError) as exc:
                results.append({"filename": name, "ok": False, "error": str(exc)})
            except Exception:  # a broken file should not take the whole upload down
                log.exception("Failed to ingest %s", name)
                results.append({"filename": name, "ok": False, "error": f"Could not read {name}."})
        status = 200 if any(r["ok"] for r in results) else 400
        return JSONResponse({"results": results}, status_code=status)

    @app.delete("/api/documents/{doc_id}")
    def delete_document(request: Request, doc_id: str):
        store, _, _ = services(request)
        if not store.delete_document(doc_id):
            raise HTTPException(404, "Document not found")
        return {"deleted": doc_id}

    @app.get("/api/documents/{doc_id}/file")
    def download_document(request: Request, doc_id: str):
        store, _, _ = services(request)
        path = store.original_path(doc_id)
        if path is None:
            raise HTTPException(404, "Document not found")
        return FileResponse(path, filename=path.name)

    # -- chat -------------------------------------------------------------------

    @app.post("/api/chat")
    def chat(request: Request, req: ChatRequest):
        _, rag, _ = services(request)
        history = [Turn(t.role, t.content) for t in req.history]
        try:
            hits, stream = rag.answer_stream(req.question, history, req.doc_ids, req.top_k)
        except OllamaError as exc:
            if not req.stream:
                raise HTTPException(503, str(exc))
            return StreamingResponse(_ndjson([{"type": "error", "message": str(exc)}]),
                                     media_type="application/x-ndjson")
        sources = [h.to_dict() for h in hits]

        if not req.stream:
            try:
                answer = "".join(stream).strip()
            except OllamaError as exc:
                raise HTTPException(503, str(exc))
            return {"answer": answer, "sources": sources}

        def events() -> Iterator[dict]:
            yield {"type": "sources", "sources": sources}
            try:
                for piece in stream:
                    yield {"type": "token", "text": piece}
            except OllamaError as exc:
                yield {"type": "error", "message": str(exc)}
                return
            yield {"type": "done"}

        return StreamingResponse(_ndjson(events()), media_type="application/x-ndjson")

    @app.post("/ask", include_in_schema=False)
    def ask(request: Request, req: ChatRequest):
        """Kept for older clients: same as /api/chat without streaming."""
        req.stream = False
        return chat(request, req)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _ndjson(events) -> Iterator[str]:
    for event in events:
        yield json.dumps(event) + "\n"


app = create_app()
