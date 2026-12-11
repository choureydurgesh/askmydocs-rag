# ADR 0002: Fully local deployment stack

## Status
Accepted

## Context
People use AskMyDocs with private documents such as contracts, statements and work files. To protect that data, keep running costs at zero and keep development simple, the whole stack must run on the user's machine and work offline.

## Decision
Run everything locally:
1. **Ollama** serves the chat model (`qwen2.5:3b` by default) and the embedding model (`nomic-embed-text`).
2. **Chroma** is the embedded, file-based vector database, stored in `vectorstore/`.
3. **FastAPI** serves the API and the chat page.

## Consequences
* **Privacy**: Documents, questions and answers never leave the user's machine.
* **Cost**: No hosting or API fees.
* **Offline**: Works without an internet connection once the models are downloaded.
* **Resource limits**: Answer speed and quality depend on the machine; larger models need more memory.
