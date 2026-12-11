"""Retrieval and prompting: find relevant chunks and ask the model to answer from them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from app.config import Settings
from app.ollama import OllamaClient
from app.store import DocumentStore, Hit

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about the user's documents.

Rules:
- Answer using ONLY the numbered sources in the latest message. Do not use outside knowledge.
- After each claim, cite the source number in square brackets, like [1] or [2][3].
- If the sources do not contain the answer, say "I couldn't find that in your documents." and stop.
- Be clear and concise. Use short paragraphs or bullet points when it helps.
- Answer in the same language as the question."""

NO_DOCUMENTS = "There are no documents yet. Upload a file first, then ask me about it."
NO_MATCH = "I couldn't find anything relevant to that in your documents."


@dataclass
class Turn:
    role: str  # "user" or "assistant"
    content: str


def retrieval_query(question: str, history: list[Turn]) -> str:
    """Make follow-ups like "and the second one?" searchable by adding the previous question."""
    previous = [t.content for t in history if t.role == "user"]
    if previous and len(question.split()) < 12:
        return f"{previous[-1]}\n{question}"
    return question


def format_sources(hits: list[Hit]) -> str:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        where = f", {hit.location}" if hit.location else ""
        blocks.append(f"[{number}] ({hit.filename}{where})\n{hit.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit], history: list[Turn], history_turns: int) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-history_turns * 2:] if history_turns > 0 else []:
        if turn.role in ("user", "assistant") and turn.content.strip():
            messages.append({"role": turn.role, "content": turn.content})
    messages.append({
        "role": "user",
        "content": f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}",
    })
    return messages


class RagService:
    def __init__(self, settings: Settings, store: DocumentStore, llm: OllamaClient):
        self.settings = settings
        self.store = store
        self.llm = llm

    def retrieve(self, question: str, history: list[Turn], doc_ids: list[str] | None, top_k: int | None) -> list[Hit]:
        return self.store.search(retrieval_query(question, history), top_k or self.settings.top_k, doc_ids)

    def answer_stream(
        self,
        question: str,
        history: list[Turn] | None = None,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
    ) -> tuple[list[Hit], Iterator[str]]:
        """Return the sources first (so the UI can show them) and a stream of answer text."""
        history = history or []
        if self.store.count_chunks() == 0:
            return [], iter([NO_DOCUMENTS])
        hits = self.retrieve(question, history, doc_ids, top_k)
        if not hits:
            return [], iter([NO_MATCH])
        messages = build_messages(question, hits, history, self.settings.history_turns)
        return hits, self.llm.chat_stream(messages)

    def answer(self, question: str, history=None, doc_ids=None, top_k=None) -> tuple[str, list[Hit]]:
        hits, stream = self.answer_stream(question, history, doc_ids, top_k)
        return "".join(stream).strip(), hits
