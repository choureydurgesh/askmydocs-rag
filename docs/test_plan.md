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
| `tests/test_search.py` | BM25 ranking and document filter, rank fusion, hybrid search finding exact codes that vector search misses, keyword index after upload/delete, reranker reordering, reranker that fails to load |
| `tests/test_ollama.py` | Qwen3-Embedding query instruction, nomic prefixes, `num_ctx`/`keep_alive`/`think` sent to Ollama, retry without `think` for older models |
| `tests/test_evaluation.py` | Sample question set, found@k and MRR counting |

## Manual checks with Ollama

1. `ollama pull qwen3.5:4b && ollama pull qwen3-embedding:0.6b`, then `uvicorn app.main:app --reload`.
2. Open <http://localhost:8000>. The status pill shows the chat model in green.
3. Upload a PDF, a .docx and an .xlsx. Each shows "Added … (n chunks)".
4. Ask a question answered in one of them. The answer streams in, cites [n], and the sources list
   shows the right file and page or heading.
5. Ask a follow-up such as "and when is it due?". It should use the previous question.
6. Tick one document and ask about another. The answer should say it couldn't find it.
7. Run `python scripts/eval.py --compare` and check that hybrid search is at least as good as vector only.
7. Upload an edited version of a file with the same name. It shows "Updated", and old content no longer appears.
8. Stop Ollama and ask again. The chat shows "Cannot reach Ollama …".
