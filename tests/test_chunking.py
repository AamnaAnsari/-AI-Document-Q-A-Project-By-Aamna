"""Unit tests for page-bounded overlapping chunking."""

import pytest

from chunking import chunk_pages
from loaders import PageContent


def test_chunks_preserve_page_numbers_and_never_cross_pages() -> None:
    pages = [
        PageContent(source_file="rl.pdf", page=1, text="Page one alpha. " * 80),
        PageContent(source_file="rl.pdf", page=2, text="Page two beta. " * 80),
    ]
    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)

    page_1_chunks = [c for c in chunks if c.page == 1]
    page_2_chunks = [c for c in chunks if c.page == 2]

    assert page_1_chunks and page_2_chunks
    assert all("beta" not in c.text for c in page_1_chunks)
    assert all("alpha" not in c.text for c in page_2_chunks)
    assert all(c.metadata["source_file"] == "rl.pdf" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_consecutive_chunks_have_overlap() -> None:
    text = " ".join(f"token{i}" for i in range(150))
    pages = [PageContent(source_file="doc.txt", page=1, text=text)]

    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=50)
    assert len(chunks) >= 2

    first_tail_words = set(chunks[0].text.split()[-5:])
    second_head_words = set(chunks[1].text.split()[:15])
    assert first_tail_words & second_head_words


def test_no_empty_chunks_produced() -> None:
    pages = [
        PageContent(source_file="doc.txt", page=1, text="   "),
        PageContent(source_file="doc.txt", page=2, text="Valid content here."),
    ]
    chunks = chunk_pages(pages, chunk_size=800, chunk_overlap=150)

    assert len(chunks) == 1
    assert chunks[0].page == 2
    assert chunks[0].text == "Valid content here."


def test_invalid_overlap_raises_value_error() -> None:
    pages = [PageContent(source_file="doc.txt", page=1, text="Hello world")]
    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=100, chunk_overlap=100)