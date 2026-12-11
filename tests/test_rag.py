from app.rag import NO_DOCUMENTS, RagService, Turn, build_messages, retrieval_query
from app.store import Hit


def hit(text, filename="a.txt", location=""):
    return Hit(text=text, doc_id="d1", filename=filename, location=location, chunk_index=0, score=0.9)


def test_follow_up_questions_include_previous_question():
    history = [Turn("user", "What is the M-form?"), Turn("assistant", "It is a form.")]
    assert retrieval_query("When is it due?", history) == "What is the M-form?\nWhen is it due?"
    long_question = "Explain in detail every single deadline that applies to people who moved abroad this year"
    assert retrieval_query(long_question, history) == long_question


def test_messages_have_numbered_sources_and_history():
    history = [Turn("user", "Hi"), Turn("assistant", "Hello")]
    messages = build_messages("Q?", [hit("alpha", location="page 2"), hit("beta", "b.pdf")], history, 3)
    assert messages[0]["role"] == "system"
    assert [m["content"] for m in messages[1:3]] == ["Hi", "Hello"]
    last = messages[-1]["content"]
    assert "[1] (a.txt, page 2)\nalpha" in last
    assert "[2] (b.pdf)\nbeta" in last
    assert last.endswith("Question: Q?")


def test_history_is_trimmed():
    history = [Turn("user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(20)]
    messages = build_messages("Q?", [hit("x")], history, history_turns=2)
    assert [m["content"] for m in messages[1:-1]] == ["m16", "m17", "m18", "m19"]


def test_answer_uses_documents(settings, store, llm):
    store.add_document("tax.txt", b"The M-form is filed by 1 July.")
    answer, hits = RagService(settings, store, llm).answer("When is the M-form filed?")
    assert answer == "The answer is 42 [1]."
    assert hits[0].filename == "tax.txt"
    assert "The M-form is filed by 1 July." in llm.messages[-1]["content"]


def test_answer_without_documents_skips_llm(settings, store, llm):
    answer, hits = RagService(settings, store, llm).answer("Anything?")
    assert answer == NO_DOCUMENTS
    assert hits == []
    assert llm.messages is None
