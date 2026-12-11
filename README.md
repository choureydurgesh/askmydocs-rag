# AskMyDocs – local RAG over your own files

Upload PDFs, Word documents, spreadsheets, text or web pages, then ask questions about them in a chat.
Answers come only from your files, cite the passages they use, and everything runs on your machine:
FastAPI for the server and chat page, Chroma for the vector index, and Ollama for embeddings and the LLM.

---

## Prerequisites

1. **Python 3.11+**
2. **[Ollama](https://ollama.com)**, running (`ollama serve`), with a chat model and an embedding model:
   ```bash
   ollama pull qwen3.5:4b              # chat model (use qwen3.5:9b with an 8 GB GPU or 16 GB+ RAM)
   ollama pull qwen3-embedding:0.6b    # embedding model, 100+ languages
   ```
   Recent Ollama versions are needed for these models. Older models still work: set `RAG_CHAT_MODEL`
   and `RAG_EMBED_MODEL` (see Configuration).
3. *(Optional)* **Reranking** for more accurate sources: `pip install -r requirements-rerank.txt`.
   It installs PyTorch and downloads the reranker model (about 1.1 GB) from Hugging Face on the first question.

### Upgrading from qwen2.5 / nomic-embed-text

Each embedding model has its own index, so after upgrading your earlier uploads are not searchable until
you run `python scripts/ingest.py --reindex` once. The originals are kept in `data/uploads/`, so nothing
has to be uploaded again. To keep the old models instead, set `RAG_CHAT_MODEL=qwen2.5:3b` and
`RAG_EMBED_MODEL=nomic-embed-text`.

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
python scripts/ingest.py                      # index the sample documents in data/samples (user guide, policy, budget)
python scripts/ingest.py ~/Documents/reports  # index every supported file in a folder
python scripts/ingest.py --reindex            # re-embed all uploads, e.g. after changing the embedding model

python scripts/ask.py "How many days can I work remotely?"
python scripts/ask.py --sources-only "How many days can I work remotely?"   # show retrieved passages, skip the LLM
```

## How search works

1. **Vector search** finds passages with a similar meaning to the question.
2. **Keyword search (BM25)** finds passages with the exact words, which matters for names, amounts, dates
   and codes such as `INV-48213`.
3. The two lists are merged with reciprocal rank fusion.
4. If the optional **reranker** is installed, it reads the question with each of the ~25 merged candidates
   and keeps the best `RAG_TOP_K`. This usually gives the biggest gain in answer accuracy, at about
   0.3–1 s extra per question on a CPU.

## Measuring retrieval quality

```bash
python scripts/eval.py                   # sample documents + data/eval/sample_questions.jsonl
python scripts/eval.py --compare         # vector only vs hybrid vs hybrid + reranker
python scripts/eval.py --docs ~/Documents/reports --questions my_questions.jsonl --show-misses
```

It indexes the documents into a temporary folder (your index is untouched) and reports how often the
right passage is in the top *k* (`found@k`), how high it ranks (`MRR`, 1.0 = always first) and the search
time per question. Write about 20 questions about your own documents, one JSON object per line:

```json
{"question": "How much can I claim for a desk chair?", "expected_file": "remote_work_policy.txt", "expected_text": "300 euros"}
```

## Configuration

Set any of these environment variables (defaults in brackets):

| Variable | Purpose |
| --- | --- |
| `RAG_CHAT_MODEL` [`qwen3.5:4b`] | Ollama model that writes answers |
| `RAG_EMBED_MODEL` [`qwen3-embedding:0.6b`] | Ollama model for embeddings. Each embedding model gets its own index, so run `ingest.py --reindex` after changing it. |
| `RAG_NUM_CTX` [`8192`] | Context window for answers, so sources and history are not cut off |
| `RAG_KEEP_ALIVE` [`30m`] | How long Ollama keeps the models loaded between questions (`-1` = always) |
| `RAG_THINK` [`false`] | Reasoning mode for models that have one; slower, rarely needed for RAG |
| `RAG_HYBRID` [`true`] | Combine keyword (BM25) and vector search |
| `RAG_CANDIDATES` [`25`] | Passages each search method returns before merging and reranking |
| `RAG_RERANK_MODEL` [`BAAI/bge-reranker-v2-m3`] | Cross-encoder reranker; used only if `requirements-rerank.txt` is installed. `off` disables it. |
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
  store.py       Chroma index + stored originals; add, replace, delete, hybrid search
  search.py      BM25 keyword index and reciprocal rank fusion
  rerank.py      Optional cross-encoder reranker
  evaluation.py  Retrieval metrics for scripts/eval.py
  ollama.py      Ollama client for embeddings and streaming chat
  rag.py         Retrieval query, prompt and answer generation
  static/        Chat page (HTML, CSS, JS; no build step)
scripts/         ingest.py, ask.py and eval.py command-line tools
data/samples/    Example documents
data/eval/       Example evaluation questions
docs/            Architecture, requirements, decisions
tests/           pytest suite
```

`vectorstore/` and `data/uploads/` hold your index and uploaded files. They are created on first run
and are ignored by git.
