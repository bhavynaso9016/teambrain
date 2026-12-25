import pytest

from teambrain.knowledge.chunking import chunk_note


def words(text: str) -> int:
    return len(text.split())


def test_sections_become_chunks_with_title_and_heading():
    body = "Intro text about the part.\n\n## Root cause\nThe clip was missing.\n\n## Fix\nA clip was added."
    chunks = chunk_note("n1", "Harness lesson", body, words, max_tokens=50)
    assert [c.heading for c in chunks] == ["", "Root cause", "Fix"]
    assert chunks[1].text == "Harness lesson - Root cause: The clip was missing."
    assert chunks[1].content == "The clip was missing."
    assert [c.id for c in chunks] == ["n1#0", "n1#1", "n1#2"]


def test_paragraphs_are_packed_within_the_token_budget():
    body = "\n\n".join(f"Paragraph {i} has exactly seven words here." for i in range(10))
    chunks = chunk_note("n", "T", body, words, max_tokens=40)
    assert len(chunks) > 1
    assert all(words(c.text) <= 40 for c in chunks)
    assert " ".join(c.content for c in chunks).count("Paragraph") == 10  # nothing lost


def test_long_paragraph_is_split_at_sentences():
    body = " ".join(f"Sentence number {i} is here." for i in range(30))
    chunks = chunk_note("n", "T", body, words, max_tokens=40)
    assert len(chunks) > 3 and all(words(c.text) <= 40 for c in chunks)
    assert all(c.content.endswith(".") for c in chunks)


def test_empty_body_uses_title_and_small_budget_is_rejected():
    assert chunk_note("n", "Only a title", "", words)[0].content == "Only a title"
    with pytest.raises(ValueError):
        chunk_note("n", "T", "text", words, max_tokens=10)
