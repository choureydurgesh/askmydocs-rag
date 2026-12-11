# Architecture – AskMyDocs

AskMyDocs is a local retrieval-augmented generation (RAG) app. Everything runs on the user's machine.

```mermaid
graph TD
    U[Browser chat page] -->|POST /api/documents| API(FastAPI app)
    U -->|POST /api/chat| API
    API -->|loaders.py: file → text sections| L[Sections with page / heading / sheet]
    L -->|chunking.py: sentence-aware chunks| E[Ollama embeddings]
    E -->|store.py| DB[(Chroma: one collection per embedding model)]
    API -->|originals| F[data/uploads/doc_id/]
    API -->|rag.py: vector + BM25 search, fuse, rerank| DB
    DB -->|numbered sources| P[Prompt: system rules + history + sources + question]
    P -->|ollama.py: streaming chat| M[Ollama chat model]
    M -->|NDJSON: sources, tokens, done| U
```

## Components

| Module | Responsibility |
| --- | --- |
| `app/loaders.py` | Picks a loader by file extension and returns text sections, each with a location (PDF page, Word heading, spreadsheet sheet and rows). |
| `app/chunking.py` | Packs whole sentences into chunks of at most `chunk_size` characters, overlapping by up to `chunk_overlap`. Over-long sentences are split at word boundaries. |
| `app/store.py` | Owns the Chroma collection and the stored originals. A document's id is derived from its file name and content hash. Uploading a changed file with the same name embeds the new version first, then deletes the old chunks, so a failed upload leaves the old version intact. Search runs vector and keyword search, fuses them and reranks when a reranker is available. |
| `app/search.py` | In-memory BM25 keyword index over all chunks (built on the first search, rebuilt after any upload or delete) and reciprocal rank fusion. |
| `app/rerank.py` | Optional cross-encoder reranker (sentence-transformers), loaded on first use. If it is not installed or fails to load, search results are used as they are. |
| `app/ollama.py` | Calls Ollama's `/api/embed` and streaming `/api/chat`, turning connection errors and missing models into readable messages. Adds the query instruction for `qwen3-embedding` and the task prefixes for `nomic-embed-text`. Sets `num_ctx`, `keep_alive` and turns reasoning mode off. |
| `app/evaluation.py` | Retrieval metrics (found@k, MRR, time per question) used by `scripts/eval.py`. |
| `app/rag.py` | Builds the retrieval query (short follow-ups include the previous question), numbers the retrieved passages, and builds the chat messages: system rules, recent history, then sources and the question. |
| `app/main.py` | HTTP API and the static chat page. Services are created at startup, so tests can inject a fake store and LLM. |
| `app/static/` | Plain HTML/CSS/JS chat page: drag-and-drop upload, document list with scoping, streaming answers with clickable citations. |

## Data on disk

* `vectorstore/` – Chroma database. Collections are named `documents-<embedding-model>`, because vectors from different models can't be compared.
* `data/uploads/<doc_id>/<filename>` – the original files, used for download and `scripts/ingest.py --reindex`.

## Prompting

The system prompt tells the model to answer only from the numbered sources, cite them as `[n]`,
say "I couldn't find that in your documents." when they don't contain the answer, and reply in the
question's language. Questions with no indexed documents, or with no retrieved passages, are answered
without calling the model.
