import hashlib
import math
import re

import pytest

from app.config import Settings
from app.store import DocumentStore


class FakeEmbedder:
    """Deterministic bag-of-words embeddings, so retrieval works without Ollama."""

    DIM = 128

    def __init__(self):
        self.calls = 0
        self.fail = False

    def embed(self, texts, kind="document"):
        if self.fail:
            from app.ollama import OllamaError
            raise OllamaError("embedding failed")
        self.calls += 1
        vectors = []
        for text in texts:
            vec = [0.0] * self.DIM
            for word in re.findall(r"\w+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FakeLLM(FakeEmbedder):
    def __init__(self, reply="The answer is 42 [1]."):
        super().__init__()
        self.reply = reply
        self.messages = None
        self.chat_error = None

    def chat_stream(self, messages):
        self.messages = messages
        if self.chat_error:
            raise self.chat_error
        for word in self.reply.split(" "):
            yield word + " "

    def status(self):
        return {"reachable": True, "missing_models": []}


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", db_dir=tmp_path / "db", chunk_size=200, chunk_overlap=40,
                    rerank_model="off")


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def store(settings, llm):
    return DocumentStore(settings, llm, reranker=None)
