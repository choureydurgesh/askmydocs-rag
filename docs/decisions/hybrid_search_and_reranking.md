# Decision: newer models, hybrid search and optional reranking

## Context

Search was vector-only with `nomic-embed-text`, and answers came from `qwen2.5:3b`. Vector search
misses exact names, amounts and codes, `nomic-embed-text` is English-focused with a 2K-token input in
Ollama, and nothing measured whether a change made retrieval better or worse.

## Decision

- Add `scripts/eval.py` and a sample question set, so every retrieval change can be measured.
- Default to `qwen3.5:4b` for answers (`qwen3.5:9b` for machines with an 8 GB GPU) and
  `qwen3-embedding:0.6b` for embeddings (100+ languages, 32K input). Queries get Qwen3-Embedding's
  instruction prefix; documents do not.
- Set `num_ctx` explicitly, keep models loaded (`keep_alive`) and turn reasoning mode off.
- Combine vector search with an in-memory BM25 index using reciprocal rank fusion.
- Rerank the fused candidates with a cross-encoder (`BAAI/bge-reranker-v2-m3`) when the optional
  `requirements-rerank.txt` is installed. Ollama cannot run rerankers, so this uses sentence-transformers.

## Consequences

- After upgrading, earlier uploads must be re-indexed once with `scripts/ingest.py --reindex`.
- The BM25 index is held in memory and rebuilt after each upload or delete. That is fine for a personal
  document set (tens of thousands of chunks); a much larger corpus would need a persistent keyword index.
- Reranking adds PyTorch (~1 GB+) and a ~1.1 GB model download, and about 0.3–1 s per question on a CPU.
  Without it the app behaves as before, apart from hybrid search.
- `Qwen3-Reranker` scores higher on benchmarks but needs its own prompt format and is not a plain
  cross-encoder in sentence-transformers, so it was left as a possible follow-up.
