# Document Chat – local RAG over your own files

Upload PDFs, Word documents, spreadsheets, text or web pages, then ask questions about them in a chat.
Answers come only from your files, cite the passages they use, and everything runs on your machine:
FastAPI for the server and chat page, Chroma for the vector index, and Ollama for embeddings and the LLM.

The project started as BelastingBuddy, a Dutch tax filing assistant. Those tax notes are kept in
`data/samples/` as example documents.

---

## Prerequisites

1. **Python 3.11+**
2. **[Ollama](https://ollama.com)**, running (`ollama serve`), with a chat model and an embedding model:
   ```bash
   ollama pull qwen2.5:3b          # chat model (use qwen2.5:7b if your machine can run it)
   ollama pull nomic-embed-text    # embedding model
   ```

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload
```

Open <http://localhost:8000>, drop files on the left, and ask a question.

* Tick documents in the list to limit answers to them; with none ticked, all documents are searched.
* Citation numbers like **[1]** in an answer open the matching passage underneath.
* Uploading a file with the same name again replaces the old version. Identical files are skipped.
* Follow-up questions use the conversation so far. **New chat** clears it.

### Supported files

| Format | Notes |
| --- | --- |
| `.pdf` | Text layer only; scanned PDFs need OCR first. Citations show the page. |
| `.docx` | Paragraphs and tables. Citations show the nearest heading. |
| `.xlsx`, `.csv` | Each row becomes `column: value` text. Citations show sheet and rows. |
| `.txt`, `.md`, `.rst`, `.json` | Plain text. |
| `.html`, `.htm` | Visible text; scripts and styles are dropped. |

Uploads are limited to 50 MB per file (`RAG_MAX_UPLOAD_MB`).

## Command line

```bash
python scripts/ingest.py                      # index the sample documents in data/samples
python scripts/ingest.py ~/Documents/reports  # index every supported file in a folder
python scripts/ingest.py --reindex            # re-embed all uploads, e.g. after changing the embedding model

python scripts/ask.py "When is the M-form due?"
python scripts/ask.py --sources-only "When is the M-form due?"   # show retrieved passages, skip the LLM
```

## Configuration

Set any of these environment variables (defaults in brackets):

| Variable | Purpose |
| --- | --- |
| `RAG_CHAT_MODEL` [`qwen2.5:3b`] | Ollama model that writes answers |
| `RAG_EMBED_MODEL` [`nomic-embed-text`] | Ollama model for embeddings. Each embedding model gets its own index, so run `ingest.py --reindex` after changing it. |
| `OLLAMA_URL` [`http://localhost:11434`] | Where Ollama runs |
| `RAG_TOP_K` [`5`] | Passages retrieved per question |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` [`900` / `150`] | Chunk length and overlap, in characters |
| `RAG_HISTORY_TURNS` [`6`] | Previous question/answer pairs sent to the model |
| `RAG_DATA_DIR` / `RAG_DB_DIR` [`data/`, `vectorstore/`] | Where uploads and the index are stored |

## API

Interactive docs are at <http://localhost:8000/docs>.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/documents` | Upload one or more files (`multipart/form-data`, field `files`) |
| `GET /api/documents` | List documents |
| `DELETE /api/documents/{doc_id}` | Remove a document and its passages |
| `GET /api/documents/{doc_id}/file` | Download the original |
| `POST /api/chat` | Ask a question. Body: `question`, optional `history`, `doc_ids`, `top_k`, `stream`. Streams NDJSON events (`sources`, `token`, `done`, `error`), or returns `{answer, sources}` with `"stream": false`. |
| `GET /health` | Counts, models and whether Ollama is reachable |

```bash
curl -F "files=@report.pdf" http://localhost:8000/api/documents
curl -X POST http://localhost:8000/api/chat -H "Content-Type: application/json" \
     -d '{"question": "Summarise the report", "stream": false}'
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake embedder and LLM, so they need neither Ollama nor network access, and they never
touch your own index. GitHub Actions runs them on every pull request.

## Repository layout

```text
app/
  main.py        FastAPI app: upload, documents, chat endpoints, serves the chat page
  config.py      Settings (all overridable by environment variables)
  loaders.py     File → text sections (PDF, Word, Excel, CSV, HTML, text)
  chunking.py    Sentence-aware chunking with overlap
  store.py       Chroma index + stored originals; add, replace, delete, search
  ollama.py      Ollama client for embeddings and streaming chat
  rag.py         Retrieval query, prompt and answer generation
  static/        Chat page (HTML, CSS, JS; no build step)
scripts/         ingest.py and ask.py command-line tools
data/samples/    Example documents
docs/            Architecture, requirements, decisions
tests/           pytest suite
```

`vectorstore/` and `data/uploads/` hold your index and uploaded files. They are created on first run
and are ignored by git.
