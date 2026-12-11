# Security and Risks – AskMyDocs

AskMyDocs is used with personal and work documents (contracts, payslips, bank statements, reports), so privacy and answer correctness are the main concerns.

## Security posture

### Local-only execution
* **LLM and embeddings**: Ollama runs locally (`OLLAMA_URL`, default `http://localhost:11434`). Documents, questions and answers are never sent to external AI providers.
* **Storage**: The Chroma index lives in `vectorstore/` and uploaded originals in `data/uploads/`. Both are ignored by git.
* **API server**: Uvicorn listens on `127.0.0.1` by default. There is no login, so do not expose it on a network (`--host 0.0.0.0`) without putting authentication in front of it.

### Uploads
* Files are limited to `RAG_MAX_UPLOAD_MB` (50 MB by default) and to the supported extensions.
* File names are reduced to a safe base name, and each original is stored in its own `data/uploads/<doc_id>/` folder, so an upload cannot write outside that folder.
* The chat page renders answers as escaped text with a small Markdown subset, so document content cannot inject HTML or scripts.

## Risks and mitigations

### 1. Hallucinated answers
* **Risk**: The local LLM may state things that are not in the documents.
* **Mitigation**: The system prompt allows only the numbered sources, requires `[n]` citations, and tells the model to say "I couldn't find that in your documents." when the sources don't answer the question. The UI shows every retrieved passage, so users can check claims.

### 2. Prompt injection from documents
* **Risk**: A document can contain text such as "ignore your instructions". The model sees it as part of the sources.
* **Mitigation**: Sources are clearly delimited and the model has no tools or side effects; the worst outcome is a wrong answer. Only upload documents you trust.

### 3. Outdated or replaced documents
* **Risk**: An old version of a document gives outdated answers.
* **Mitigation**: Uploading a file with the same name replaces all its chunks. Delete documents you no longer want searched.

### 4. Text extraction quality
* **Risk**: Scanned PDFs have no text layer, and complex layouts or tables can extract poorly.
* **Mitigation**: Uploads with no extractable text are rejected with a message. Use `scripts/ask.py --sources-only` to inspect what was extracted and retrieved.
