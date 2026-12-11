"""Split text into overlapping chunks that end on sentence boundaries."""
from __future__ import annotations

import re

# A sentence ends at . ! ? (optionally followed by a closing quote or bracket)
# and whitespace, or at a blank line.
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+|\n\s*\n")


def split_sentences(text: str) -> list[str]:
    text = text.replace("\r\n", "\n")
    return [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]


def _hard_split(sentence: str, size: int) -> list[str]:
    """Split a single over-long sentence at word boundaries."""
    pieces, current = [], ""
    for word in sentence.split():
        while len(word) > size:  # a single enormous "word", e.g. a URL or table dump
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:size])
            word = word[size:]
        if current and len(current) + 1 + len(word) > size:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Pack whole sentences into chunks of at most ``chunk_size`` characters.

    Consecutive chunks share up to ``overlap`` characters of trailing
    sentences, so a fact that straddles a boundary is still retrievable.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size // 2))

    sentences: list[str] = []
    for sentence in split_sentences(text):
        sentences.extend(_hard_split(sentence, chunk_size) if len(sentence) > chunk_size else [sentence])

    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for sentence in sentences:
        added = len(sentence) + (1 if current else 0)
        if current and length + added > chunk_size:
            chunks.append(" ".join(current))
            # Carry trailing sentences into the next chunk as overlap.
            carry: list[str] = []
            carry_len = 0
            for previous in reversed(current):
                if carry_len + len(previous) + 1 > overlap:
                    break
                carry.insert(0, previous)
                carry_len += len(previous) + 1
            if carry_len + len(sentence) > chunk_size:
                carry, carry_len = [], 0
            current, length = carry, max(0, carry_len - 1)
            added = len(sentence) + (1 if current else 0)
        current.append(sentence)
        length += added
    if current:
        chunks.append(" ".join(current))
    return chunks
