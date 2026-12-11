from app.chunking import chunk_text, split_sentences


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n ") == []


def test_short_text_is_one_chunk():
    assert chunk_text("Short text.", chunk_size=50) == ["Short text."]


def test_chunks_end_on_sentence_boundaries():
    text = "One two three. Four five six. Seven eight nine. Ten eleven twelve."
    chunks = chunk_text(text, chunk_size=32, overlap=0)
    assert chunks == ["One two three. Four five six.", "Seven eight nine.", "Ten eleven twelve."]
    assert all(c.endswith(".") for c in chunks)


def test_overlap_repeats_trailing_sentence():
    text = "Alpha beta. Gamma delta. Epsilon zeta. Eta theta."
    chunks = chunk_text(text, chunk_size=26, overlap=13)
    assert chunks[0] == "Alpha beta. Gamma delta."
    assert chunks[1].startswith("Gamma delta.")


def test_no_chunk_exceeds_size_even_with_long_sentences():
    text = ("word " * 500).strip() + ". " + "x" * 1000 + ". Short end."
    for chunk in chunk_text(text, chunk_size=120, overlap=30):
        assert 0 < len(chunk) <= 120


def test_all_text_is_kept():
    text = " ".join(f"Sentence number {i}." for i in range(100))
    joined = " ".join(chunk_text(text, chunk_size=150, overlap=0))
    assert joined == text


def test_split_sentences_handles_blank_lines_and_questions():
    assert split_sentences("Is it? Yes!\n\nHeading\nNext line.") == ["Is it?", "Yes!", "Heading\nNext line."]
