"""Keyword search (BM25) and rank fusion, used next to vector search.

Vector search finds passages with a similar meaning but often misses exact
names, amounts, dates and codes. BM25 finds exact words. Reciprocal rank
fusion merges the two ranked lists without needing comparable scores.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """An in-memory Okapi BM25 index over chunk texts, keyed by chunk id."""

    def __init__(self, ids: list[str], texts: list[str], doc_ids: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.ids = ids
        self.doc_ids = doc_ids
        self.term_freqs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        doc_freq: Counter = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        n = len(texts)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()}
        # Inverted index: term -> positions of chunks that contain it, so a query only scores those.
        self.postings: dict[str, list[int]] = {}
        for position, tf in enumerate(self.term_freqs):
            for term in tf:
                self.postings.setdefault(term, []).append(position)

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query: str, top_k: int, doc_ids: Iterable[str] | None = None) -> list[tuple[str, float]]:
        allowed = set(doc_ids) if doc_ids else None
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for position in self.postings[term]:
                if allowed is not None and self.doc_ids[position] not in allowed:
                    continue
                tf = self.term_freqs[position][term]
                norm = 1 - self.b + self.b * self.lengths[position] / (self.avg_length or 1.0)
                scores[position] = scores.get(position, 0.0) + idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        best = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [(self.ids[position], score) for position, score in best]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge ranked id lists: each list adds 1 / (k + rank) for every id it contains."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
