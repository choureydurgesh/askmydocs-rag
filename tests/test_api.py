import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.ollama import OllamaError


@pytest.fixture
def client(settings, store, llm):
    with TestClient(create_app(settings, store=store, llm=llm)) as c:
        yield c


def upload(client, *files):
    return client.post("/api/documents", files=[("files", f) for f in files])


def events(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_index_page_and_health(client):
    assert "AskMyDocs" in client.get("/").text
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert ".docx" in health["supported_extensions"]


def test_upload_list_download_delete(client):
    response = upload(client, ("warranty.txt", b"Warranty claims must be filed within 30 days.", "text/plain"))
    assert response.status_code == 200
    [result] = response.json()["results"]
    assert result["ok"] and result["document"]["status"] == "added"
    doc_id = result["document"]["doc_id"]

    [doc] = client.get("/api/documents").json()
    assert doc["filename"] == "warranty.txt"
    assert client.get(f"/api/documents/{doc_id}/file").content == b"Warranty claims must be filed within 30 days."

    assert client.delete(f"/api/documents/{doc_id}").status_code == 200
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404


def test_upload_reports_bad_files_without_failing_good_ones(client):
    response = upload(
        client,
        ("good.txt", b"Useful text.", "text/plain"),
        ("photo.png", b"\x89PNG", "image/png"),
        ("empty.txt", b"", "text/plain"),
    )
    assert response.status_code == 200
    ok = {r["filename"]: r["ok"] for r in response.json()["results"]}
    assert ok == {"good.txt": True, "photo.png": False, "empty.txt": False}


def test_upload_of_only_bad_files_is_400(client):
    assert upload(client, ("photo.png", b"\x89PNG", "image/png")).status_code == 400


def test_chat_streams_sources_then_tokens(client, llm):
    upload(client, ("warranty.txt", b"Warranty claims must be filed within 30 days.", "text/plain"))
    response = client.post("/api/chat", json={
        "question": "When must a warranty claim be filed?",
        "history": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
    })
    assert response.headers["content-type"].startswith("application/x-ndjson")
    stream = events(response)
    assert stream[0]["type"] == "sources"
    assert stream[0]["sources"][0]["filename"] == "warranty.txt"
    assert "".join(e["text"] for e in stream if e["type"] == "token").strip() == "The answer is 42 [1]."
    assert stream[-1] == {"type": "done"}
    assert [m["content"] for m in llm.messages[1:3]] == ["Hi", "Hello"]


def test_chat_without_streaming(client):
    upload(client, ("warranty.txt", b"Warranty claims must be filed within 30 days.", "text/plain"))
    body = client.post("/api/chat", json={"question": "Warranty?", "stream": False}).json()
    assert body["answer"] == "The answer is 42 [1]."
    assert body["sources"][0]["filename"] == "warranty.txt"
    # The old endpoint still works.
    assert client.post("/ask", json={"question": "Warranty?"}).json()["answer"] == "The answer is 42 [1]."


def test_chat_scoped_to_selected_documents(client):
    a = upload(client, ("a.txt", b"Apples are red.", "text/plain")).json()["results"][0]["document"]
    upload(client, ("b.txt", b"Bananas are yellow.", "text/plain"))
    body = client.post("/api/chat", json={"question": "colour?", "doc_ids": [a["doc_id"]], "stream": False}).json()
    assert {s["filename"] for s in body["sources"]} == {"a.txt"}


def test_chat_with_no_documents(client):
    body = client.post("/api/chat", json={"question": "Anything?", "stream": False}).json()
    assert "no documents" in body["answer"].lower()
    assert body["sources"] == []


def test_chat_reports_ollama_errors(client, llm):
    upload(client, ("warranty.txt", b"Some text.", "text/plain"))
    llm.chat_error = OllamaError("Cannot reach Ollama")
    stream = events(client.post("/api/chat", json={"question": "Some?"}))
    assert stream[-1] == {"type": "error", "message": "Cannot reach Ollama"}
    response = client.post("/api/chat", json={"question": "Some?", "stream": False})
    assert response.status_code == 503


def test_empty_question_is_rejected(client):
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
