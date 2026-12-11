# Test Plan

## Automated tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite uses a deterministic fake embedder and a fake LLM (`tests/conftest.py`) and a temporary
directory for the index, so it runs without Ollama or network access and never touches your data.
GitHub Actions (`.github/workflows/tests.yml`) runs it on Python 3.11 and 3.12 for every pull request.

| File | Covers |
| --- | --- |
| `tests/test_chunking.py` | Sentence boundaries, overlap, maximum size, no lost text |
| `tests/test_loaders.py` | PDF pages, Word headings and tables, CSV, Excel, HTML, text encodings, unsupported types |
| `tests/test_store.py` | Add, search, scoping to documents, unchanged re-upload, replacing a changed file, failed embedding keeps the old version, delete, file name sanitising, persistence |
| `tests/test_rag.py` | Follow-up retrieval queries, prompt layout, history trimming, no-documents answer |
| `tests/test_api.py` | Upload (mixed good and bad files), list, download, delete, streaming and non-streaming chat, scoping, Ollama errors |

## Manual checks with Ollama

1. `ollama pull qwen2.5:3b && ollama pull nomic-embed-text`, then `uvicorn app.main:app --reload`.
2. Open <http://localhost:8000>. The status pill shows the chat model in green.
3. Upload a PDF, a .docx and an .xlsx. Each shows "Added … (n chunks)".
4. Ask a question answered in one of them. The answer streams in, cites [n], and the sources list
   shows the right file and page or heading.
5. Ask a follow-up such as "and when is it due?". It should use the previous question.
6. Tick one document and ask about another. The answer should say it couldn't find it.
7. Upload an edited version of a file with the same name. It shows "Updated", and old content no longer appears.
8. Stop Ollama and ask again. The chat shows "Cannot reach Ollama …".
