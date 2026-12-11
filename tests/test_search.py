from dataclasses import replace

from app.search import BM25Index, reciprocal_rank_fusion, tokenize
from app.store import DocumentStore


class FlatEmbedder:
    """Gives every text the same vector, so vector search has no idea what is relevant."""

    def embed(self, texts, kind="document"):
        return [[1.0, 0.0, 0.0] for _ in texts]


class ReverseReranker:
    """Scores passages by how many times they mention 'chair', so the test can see the reorder."""

    def __init__(self):
        self.calls = 0

    def score(self, query, texts):
        self.calls += 1
        return [float(t.lower().count("chair")) for t in texts]


FILLER = [f"Meeting notes number {i}. The team discussed general planning topics." for i in range(30)]


def test_tokenize_keeps_numbers_and_codes():
    assert tokenize("Invoice INV-48213 costs €1,200.") == ["invoice", "inv", "48213", "costs", "1", "200"]


def test_bm25_ranks_exact_terms_first_and_filters_documents():
    index = BM25Index(
        ids=["a", "b", "c"],
        texts=["the cat sat on the mat", "invoice 48213 is overdue", "the dog barked"],
        doc_ids=["d1", "d2", "d2"],
    )
    assert index.search("when is invoice 48213 due", top_k=2)[0][0] == "b"
    assert index.search("invoice 48213", top_k=5, doc_ids=["d1"]) == []
    assert index.search("no matching words", top_k=5) == []


def test_reciprocal_rank_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "x", "y"]])
    assert fused[0][0] == "b"  # in both lists
    assert {item for item, _ in fused} == {"a", "b", "c", "x", "y"}


def test_hybrid_search_finds_exact_code_that_vectors_miss(settings):
    store = DocumentStore(settings, FlatEmbedder(), reranker=None)
    for i, text in enumerate(FILLER):
        store.add_document(f"notes{i}.txt", text.encode())
    target = store.add_document("invoice.txt", b"Invoice INV-48213 must be paid by 1 March.")

    hits = store.search("When is INV-48213 due?", top_k=3)
    assert target.doc_id in {h.doc_id for h in hits}

    vector_only = DocumentStore(replace(settings, hybrid_search=False), FlatEmbedder(), reranker=None)
    hits = vector_only.search("When is INV-48213 due?", top_k=3)
    assert target.doc_id not in {h.doc_id for h in hits}  # shows why hybrid search is needed


def test_keyword_index_follows_adds_and_deletes(settings):
    store = DocumentStore(settings, FlatEmbedder(), reranker=None)
    store.add_document("a.txt", b"The zebra policy applies to everyone.")
    assert store.search("zebra", top_k=1)[0].filename == "a.txt"
    later = store.add_document("b.txt", b"Giraffe rules are listed here.")
    assert store.search("giraffe", top_k=1)[0].doc_id == later.doc_id
    store.delete_document(later.doc_id)
    assert all(h.doc_id != later.doc_id for h in store.search("giraffe", top_k=5))


def test_hybrid_search_respects_document_filter(settings):
    store = DocumentStore(settings, FlatEmbedder(), reranker=None)
    a = store.add_document("a.txt", b"Parking costs 5 euros per day.")
    b = store.add_document("b.txt", b"Lunch costs 7 euros per day.")
    hits = store.search("parking costs", top_k=5, doc_ids=[b.doc_id])
    assert hits and {h.doc_id for h in hits} == {b.doc_id}
    assert a.doc_id not in {h.doc_id for h in hits}


def test_reranker_reorders_candidates(settings, llm):
    reranker = ReverseReranker()
    store = DocumentStore(settings, llm, reranker=reranker)
    store.add_document("budget.txt", b"The equipment budget covers laptops and monitors for the IT team.")
    chair = store.add_document("chair.txt", b"Employees can claim a chair. The chair allowance is 300 euros per chair.")

    hits = store.search("equipment budget laptops monitors", top_k=1)
    assert reranker.calls == 1
    assert hits[0].doc_id == chair.doc_id
    assert hits[0].score == 3.0


def test_reranker_that_is_unavailable_is_ignored(settings, llm):
    class Unavailable:
        def score(self, query, texts):
            return None

    store = DocumentStore(settings, llm, reranker=Unavailable())
    store.add_document("budget.txt", b"The equipment budget covers laptops.")
    store.add_document("bread.txt", b"Bake bread with flour and yeast.")
    assert store.search("equipment budget", top_k=1)[0].filename == "budget.txt"


def test_cross_encoder_reranker_loads_lazily_and_turns_off_if_loading_fails(monkeypatch):
    import sys
    import types

    from app.rerank import CrossEncoderReranker

    loads = []

    class BrokenCrossEncoder:
        def __init__(self, name, max_length=None):
            loads.append(name)
            raise OSError("no network")

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=BrokenCrossEncoder))
    reranker = CrossEncoderReranker("some/model")
    assert loads == []  # nothing loaded until the first question
    assert reranker.score("q", ["a", "b"]) is None
    assert reranker.score("q", ["a", "b"]) is None
    assert loads == ["some/model"]  # not retried on every question


def test_cross_encoder_reranker_scores_pairs(monkeypatch):
    import sys
    import types

    from app.rerank import CrossEncoderReranker

    class TinyCrossEncoder:
        def __init__(self, name, max_length=None):
            pass

        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            return [len(passage) for _, passage in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=TinyCrossEncoder))
    assert CrossEncoderReranker("m").score("q", ["ab", "abcd"]) == [2.0, 4.0]


def test_make_reranker_respects_off(settings):
    from app.rerank import make_reranker

    assert make_reranker(replace(settings, rerank_model="off")) is None
