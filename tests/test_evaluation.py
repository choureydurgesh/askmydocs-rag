from pathlib import Path

import pytest

from app.config import BASE_DIR
from app.evaluation import EvalQuestion, evaluate, load_questions

SAMPLES = BASE_DIR / "data" / "samples"
QUESTIONS = BASE_DIR / "data" / "eval" / "sample_questions.jsonl"


def test_sample_questions_load_and_point_at_sample_files():
    questions = load_questions(QUESTIONS)
    assert len(questions) >= 20
    names = {p.name for p in SAMPLES.iterdir()}
    assert {q.expected_file for q in questions} <= names


def test_evaluate_counts_hits_and_ranks(store):
    store.add_document("warranty.txt", b"The warranty covers manufacturing defects for two years.")
    store.add_document("bread.txt", b"To bake bread, mix flour, water, salt and yeast.")
    questions = [
        EvalQuestion("How long is the warranty for defects?", "warranty.txt", "two years"),
        EvalQuestion("How do I bake bread?", "bread.txt", "yeast"),
        EvalQuestion("How do I bake bread?", "bread.txt", "sourdough starter"),  # text not in the file
    ]
    result = evaluate(store, questions, top_k=1)
    assert result.found == 2
    assert result.hit_rate == pytest.approx(2 / 3)
    assert result.mrr == pytest.approx(2 / 3)
    assert result.misses == ["How do I bake bread?"]


def test_bad_question_line_is_reported(tmp_path: Path):
    path = tmp_path / "q.jsonl"
    path.write_text('{"question": "no file"}\n')
    with pytest.raises(ValueError, match="line 1"):
        load_questions(path)
