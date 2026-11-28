import pytest

from rag.chunker import chunk_pages, split_text
from rag.loader import Page


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", chunk_size=100, overlap=10) == ["Hello world."]


def test_chunks_respect_max_size():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    chunks = split_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_neighbouring_chunks_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, chunk_size=100, overlap=30)
    for left, right in zip(chunks, chunks[1:]):
        assert left.split()[-1] in right.split()


def test_no_text_is_lost():
    words = [f"w{i}" for i in range(400)]
    chunks = split_text(" ".join(words), chunk_size=120, overlap=20)
    assert set(" ".join(chunks).split()) == set(words)


def test_prefers_paragraph_boundaries():
    text = ("A" * 80) + "\n\n" + ("B" * 80)
    assert split_text(text, chunk_size=100, overlap=0) == ["A" * 80, "B" * 80]


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, overlap=10)


def test_chunk_pages_keeps_page_numbers():
    pages = [Page("x " * 300, "a.pdf", 1), Page("short page", "a.pdf", 2)]
    chunks = chunk_pages(pages, chunk_size=100, overlap=10)
    assert {c.page for c in chunks} == {1, 2}
    assert len({c.id for c in chunks}) == len(chunks)
