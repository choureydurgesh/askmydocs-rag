"""Measure retrieval quality on a set of questions with known answers.

Each question names the file that answers it and, optionally, a short piece of
text that the right passage contains. A question counts as found when one of
the top ``k`` passages is from that file and contains that text.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.store import DocumentStore


@dataclass
class EvalQuestion:
    question: str
    expected_file: str
    expected_text: str = ""


@dataclass
class EvalResult:
    name: str
    top_k: int
    questions: int = 0
    found: int = 0
    reciprocal_rank_sum: float = 0.0
    seconds: float = 0.0
    misses: list[str] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        return self.found / self.questions if self.questions else 0.0

    @property
    def mrr(self) -> float:
        return self.reciprocal_rank_sum / self.questions if self.questions else 0.0

    @property
    def ms_per_question(self) -> float:
        return 1000 * self.seconds / self.questions if self.questions else 0.0


def load_questions(path: Path) -> list[EvalQuestion]:
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            data = json.loads(line)
            questions.append(EvalQuestion(data["question"], data["expected_file"], data.get("expected_text", "")))
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{path}, line {number}: expected question and expected_file ({exc})") from exc
    return questions


def evaluate(store: DocumentStore, questions: list[EvalQuestion], top_k: int, name: str = "") -> EvalResult:
    result = EvalResult(name=name, top_k=top_k)
    for q in questions:
        started = time.perf_counter()
        hits = store.search(q.question, top_k)
        result.seconds += time.perf_counter() - started
        result.questions += 1
        expected = q.expected_text.lower()
        for rank, hit in enumerate(hits, start=1):
            if hit.filename == q.expected_file and expected in hit.text.lower():
                result.found += 1
                result.reciprocal_rank_sum += 1.0 / rank
                break
        else:
            result.misses.append(q.question)
    return result
