import json
from dataclasses import replace

import pytest

from app import ollama as ollama_module
from app.ollama import OllamaClient, OllamaError


class FakeResponse:
    def __init__(self, status=200, body=None, lines=()):
        self.status_code = status
        self.ok = status < 400
        self._body = body or {}
        self.text = json.dumps(self._body)
        self._lines = [json.dumps(line).encode() for line in lines]

    def json(self):
        return self._body

    def iter_lines(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def posts(monkeypatch):
    calls = []
    replies = []

    def fake_post(url, json=None, stream=False, timeout=None):
        calls.append((url, json))
        return replies.pop(0)

    monkeypatch.setattr(ollama_module.requests, "post", fake_post)
    return calls, replies


def test_qwen3_embedding_prefixes_queries_only(settings, posts):
    calls, replies = posts
    client = OllamaClient(replace(settings, embed_model="qwen3-embedding:0.6b"))
    replies += [FakeResponse(body={"embeddings": [[0.1]]}), FakeResponse(body={"embeddings": [[0.2]]})]
    client.embed(["what is the policy?"], kind="query")
    client.embed(["The policy says..."], kind="document")
    assert calls[0][1]["input"][0].startswith("Instruct: ")
    assert calls[0][1]["input"][0].endswith("\nQuery: what is the policy?")
    assert calls[1][1]["input"] == ["The policy says..."]
    assert calls[0][1]["keep_alive"] == settings.keep_alive


def test_nomic_prefixes_are_kept(settings, posts):
    calls, replies = posts
    client = OllamaClient(replace(settings, embed_model="nomic-embed-text"))
    replies.append(FakeResponse(body={"embeddings": [[0.1]]}))
    client.embed(["hello"], kind="query")
    assert calls[0][1]["input"] == ["search_query: hello"]


def test_chat_sends_context_keep_alive_and_no_thinking(settings, posts):
    calls, replies = posts
    replies.append(FakeResponse(lines=[
        {"message": {"content": "", "thinking": "hmm"}},
        {"message": {"content": "Hello"}},
        {"message": {"content": " there"}, "done": True},
    ]))
    answer = OllamaClient(settings).chat([{"role": "user", "content": "hi"}])
    payload = calls[0][1]
    assert answer == "Hello there"
    assert payload["think"] is False
    assert payload["keep_alive"] == settings.keep_alive
    assert payload["options"]["num_ctx"] == settings.num_ctx


def test_chat_retries_without_think_for_older_models(settings, posts):
    calls, replies = posts
    replies += [
        FakeResponse(status=400, body={"error": '"qwen2.5:3b" does not support thinking'}),
        FakeResponse(lines=[{"message": {"content": "ok"}, "done": True}]),
    ]
    assert OllamaClient(settings).chat([{"role": "user", "content": "hi"}]) == "ok"
    assert "think" in calls[0][1] and "think" not in calls[1][1]


def test_other_chat_errors_are_not_retried(settings, posts):
    calls, replies = posts
    replies.append(FakeResponse(status=500, body={"error": "out of memory"}))
    with pytest.raises(OllamaError, match="out of memory"):
        OllamaClient(settings).chat([{"role": "user", "content": "hi"}])
    assert len(calls) == 1
