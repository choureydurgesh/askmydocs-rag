# ADR 0003: Generalize from Dutch tax guidance to any documents (AskMyDocs)

# Status
Accepted

# Context
The v1 prototype answered Dutch tax questions from three bundled text files. The goal changed to a
general assistant: upload any document (PDF, Word, spreadsheets, text) and chat about it.

# Decision
- Keep the local stack (FastAPI, Chroma, Ollama) so documents never leave the machine.
- Add per-format loaders that keep page, heading or sheet locations for citations.
- Use Ollama embeddings (`nomic-embed-text`) instead of Chroma's default model, with one collection per embedding model.
- Replace the coding model (`qwen2.5-coder:1.5b`) with a general instruction model (`qwen2.5:3b` by default).
- Serve a plain HTML/JS chat page from FastAPI instead of depending on Open WebUI.
- Identify documents by file name and content hash, so re-uploading a changed file replaces its chunks.

# Consequences
- The tax notes become sample documents in `data/samples/`; the prompt is no longer tax-specific.
- Existing `vectorstore/` contents are not reused; documents must be ingested again.
- Scanned PDFs and legacy `.doc` files are not supported yet (they need OCR or conversion).
