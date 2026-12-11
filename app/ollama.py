"""Small client for the local Ollama server: embeddings and chat."""
from __future__ import annotations

import json
from typing import Iterator

import requests

from app.config import Settings


QWEN3_EMBED_TASK = "Given a question, retrieve passages from the user's documents that answer it"


class OllamaError(RuntimeError):
    """Ollama is unreachable or rejected the request. The message is shown to the user."""


class OllamaClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.base = settings.ollama_url

    # -- helpers ------------------------------------------------------------

    def _post(self, path: str, payload: dict, stream: bool = False) -> requests.Response:
        try:
            response = requests.post(
                f"{self.base}{path}", json=payload, stream=stream, timeout=self.settings.request_timeout
            )
        except requests.ConnectionError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base}. Start it with `ollama serve`."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaError("Ollama took too long to answer.") from exc
        if response.status_code == 404:
            model = payload.get("model", "")
            raise OllamaError(f"Ollama does not have the model '{model}'. Run `ollama pull {model}`.")
        if not response.ok:
            try:
                detail = response.json().get("error", response.text)
            except ValueError:
                detail = response.text
            raise OllamaError(f"Ollama error ({response.status_code}): {detail}")
        return response

    def _prefix(self, kind: str) -> str:
        model = self.settings.embed_model
        # nomic-embed-text is trained with task prefixes and retrieves better with them.
        if "nomic-embed" in model:
            return "search_query: " if kind == "query" else "search_document: "
        # Qwen3-Embedding expects an instruction on queries only; documents are embedded as they are.
        if "qwen3-embedding" in model and kind == "query":
            return f"Instruct: {QWEN3_EMBED_TASK}\nQuery: "
        return ""

    # -- public API -----------------------------------------------------------

    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        prefix = self._prefix(kind)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 32):
            batch = [prefix + t for t in texts[start:start + 32]]
            response = self._post("/api/embed", {
                "model": self.settings.embed_model,
                "input": batch,
                "keep_alive": self.settings.keep_alive,
            })
            vectors.extend(response.json()["embeddings"])
        return vectors

    def chat(self, messages: list[dict]) -> str:
        return "".join(self.chat_stream(messages))

    def chat_stream(self, messages: list[dict]) -> Iterator[str]:
        payload = {
            "model": self.settings.chat_model,
            "messages": messages,
            "stream": True,
            "think": self.settings.think,
            "keep_alive": self.settings.keep_alive,
            "options": {
                "temperature": self.settings.temperature,
                "num_predict": self.settings.max_answer_tokens,
                "num_ctx": self.settings.num_ctx,
            },
        }
        try:
            response = self._post("/api/chat", payload, stream=True)
        except OllamaError as exc:
            # Models without a reasoning mode (e.g. qwen2.5) may reject the "think" field.
            if "think" not in str(exc).lower():
                raise
            payload = {key: value for key, value in payload.items() if key != "think"}
            response = self._post("/api/chat", payload, stream=True)
        with response:
            for line in response.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("error"):
                    raise OllamaError(f"Ollama error: {data['error']}")
                # Only the answer is streamed; any "thinking" text is left out.
                piece = data.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if data.get("done"):
                    break

    def status(self) -> dict:
        """Report whether Ollama is up and which configured models are missing."""
        try:
            response = requests.get(f"{self.base}/api/tags", timeout=5)
            response.raise_for_status()
        except requests.RequestException:
            return {"reachable": False, "missing_models": []}
        names = {m.get("name", "") for m in response.json().get("models", [])}
        names |= {n.split(":")[0] for n in names if n.endswith(":latest")}
        missing = [m for m in (self.settings.chat_model, self.settings.embed_model) if m not in names]
        return {"reachable": True, "missing_models": missing}
