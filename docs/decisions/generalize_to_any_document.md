# ADR 0003: Support any common document type

# Status
Accepted

# Context
The first prototype only indexed a few bundled text files, using a small coding model and Chroma's default embeddings. Users need to upload their own files in common formats and chat about them.

# Decision
- Add per-format loaders (PDF, Word, Excel, CSV, HTML, Markdown, text) that keep page, heading or sheet locations for citations.
- Use Ollama embeddings (`nomic-embed-text`), with one Chroma collection per embedding model.
- Use a general instruction model (`qwen2.5:3b` by default) instead of a coding model.
- Serve a plain HTML/JS chat page from FastAPI.
- Identify documents by file name and content hash, so re-uploading a changed file replaces its chunks.

# Consequences
- The prompt is generic: answer only from the numbered sources and cite them.
- Changing the embedding model needs a re-index (`scripts/ingest.py --reindex`).
- Scanned PDFs and legacy `.doc` files are not supported yet.
