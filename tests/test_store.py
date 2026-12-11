import pytest

from app.ollama import OllamaError
from app.store import DocumentStore, EmptyDocument

TAX = b"The M-form is used in the year you migrate to or from the Netherlands. File it by 1 July."
COOKING = b"To bake bread, mix flour, water, salt and yeast. Let the dough rise for two hours."


def test_add_list_and_search(store):
    tax = store.add_document("tax.txt", TAX)
    store.add_document("bread.txt", COOKING)
    assert tax.status == "added"
    assert {d.filename for d in store.list_documents()} == {"tax.txt", "bread.txt"}

    hits = store.search("When is the M-form used when you migrate?", top_k=1)
    assert hits[0].filename == "tax.txt"
    assert hits[0].doc_id == tax.doc_id


def test_search_can_be_limited_to_documents(store):
    tax = store.add_document("tax.txt", TAX)
    bread = store.add_document("bread.txt", COOKING)
    hits = store.search("M-form migrate", top_k=5, doc_ids=[bread.doc_id])
    assert hits and all(h.doc_id == bread.doc_id for h in hits)
    hits = store.search("M-form migrate", top_k=5, doc_ids=[bread.doc_id, tax.doc_id])
    assert {h.doc_id for h in hits} == {tax.doc_id, bread.doc_id}


def test_same_file_again_is_unchanged(store, llm):
    first = store.add_document("tax.txt", TAX)
    calls = llm.calls
    again = store.add_document("tax.txt", TAX)
    assert again.status == "unchanged"
    assert again.doc_id == first.doc_id
    assert llm.calls == calls  # nothing re-embedded


def test_changed_file_replaces_old_chunks(store):
    long_text = b" ".join([b"Old sentence number %d about taxes." % i for i in range(40)])
    store.add_document("tax.txt", long_text)
    old_chunks = store.count_chunks()
    updated = store.add_document("tax.txt", TAX)

    assert updated.status == "replaced"
    assert old_chunks > 1
    assert store.count_chunks() == updated.chunks
    [doc] = store.list_documents()
    assert doc.doc_id == updated.doc_id
    assert all("Old sentence" not in h.text for h in store.search("old sentence taxes", top_k=10))


def test_failed_embedding_keeps_previous_version(store, llm):
    original = store.add_document("tax.txt", TAX)
    llm.fail = True
    with pytest.raises(OllamaError):
        store.add_document("tax.txt", COOKING)
    [doc] = store.list_documents()
    assert doc.doc_id == original.doc_id


def test_delete_removes_chunks_and_original(store):
    info = store.add_document("tax.txt", TAX)
    assert store.original_path(info.doc_id).read_bytes() == TAX
    assert store.delete_document(info.doc_id)
    assert store.count_chunks() == 0
    assert store.original_path(info.doc_id) is None
    assert not store.delete_document(info.doc_id)


def test_document_without_text_is_rejected(store):
    with pytest.raises(EmptyDocument):
        store.add_document("blank.txt", b"   \n  ")


def test_filenames_are_sanitised(store):
    info = store.add_document("../../etc/passwd.txt", TAX)
    assert info.filename == "passwd.txt"
    assert store.original_path(info.doc_id).parent.parent == store.settings.uploads_dir


def test_index_persists_between_instances(settings, llm):
    DocumentStore(settings, llm).add_document("tax.txt", TAX)
    reopened = DocumentStore(settings, llm)
    assert [d.filename for d in reopened.list_documents()] == ["tax.txt"]


def test_embedding_model_gets_its_own_collection(settings, llm):
    from dataclasses import replace
    DocumentStore(settings, llm).add_document("tax.txt", TAX)
    other = DocumentStore(replace(settings, embed_model="another-model"), llm)
    assert other.count_chunks() == 0
