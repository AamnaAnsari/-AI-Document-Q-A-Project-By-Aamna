"""Unit tests for page-aware document loading and OCR fallback (offline)."""

import io

from pypdf import PdfWriter
import pytest

from loaders import TXT_PSEUDO_PAGE_SIZE, DocumentLoadError, load_document


def _make_blank_pdf_bytes() -> bytes:
    """Create a valid 1-page PDF with no embedded text (simulates a scanned PDF)."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_load_short_txt_is_single_page() -> None:
    fake_file = io.BytesIO(b"Reinforcement learning teaches an agent via rewards.")
    pages = load_document(fake_file, filename="notes.txt")

    assert len(pages) == 1
    assert pages[0].page == 1
    assert pages[0].source_file == "notes.txt"
    assert pages[0].is_ocr is False
    assert "rewards" in pages[0].text


def test_load_long_txt_creates_pseudo_pages() -> None:
    paragraph = "Policy gradient methods optimize expected return directly. " * 80
    long_text = (paragraph + "\n\n") * 3
    assert len(long_text) > TXT_PSEUDO_PAGE_SIZE

    fake_file = io.BytesIO(long_text.encode("utf-8"))
    pages = load_document(fake_file, filename="long_notes.txt")

    assert len(pages) >= 2
    assert [p.page for p in pages] == list(range(1, len(pages) + 1))
    assert all(p.text.strip() for p in pages)


def test_empty_txt_raises_load_error() -> None:
    fake_file = io.BytesIO(b"   \n\t  ")
    with pytest.raises(DocumentLoadError, match="empty"):
        load_document(fake_file, filename="blank.txt")


def test_unsupported_extension_raises_load_error() -> None:
    fake_file = io.BytesIO(b"some content")
    with pytest.raises(DocumentLoadError, match="Unsupported file type"):
        load_document(fake_file, filename="slides.pptx")


def test_corrupt_pdf_raises_load_error() -> None:
    fake_pdf = io.BytesIO(b"not a valid pdf binary")
    with pytest.raises(DocumentLoadError, match="Could not read PDF"):
        load_document(fake_pdf, filename="broken.pdf")


def test_scanned_pdf_without_ocr_raises_load_error() -> None:
    blank_pdf = io.BytesIO(_make_blank_pdf_bytes())
    with pytest.raises(DocumentLoadError, match="No readable text found"):
        load_document(blank_pdf, filename="scanned.pdf", ocr_fn=None)


def test_scanned_pdf_uses_ocr_fallback() -> None:
    blank_pdf = io.BytesIO(_make_blank_pdf_bytes())
    captured_bytes: list[bytes] = []

    def fake_ocr(png_bytes: bytes) -> str:
        captured_bytes.append(png_bytes)
        return "iFreelance Pro 100X Complete Course"

    pages = load_document(blank_pdf, filename="scanned.pdf", ocr_fn=fake_ocr)

    assert len(pages) == 1
    assert pages[0].page == 1
    assert pages[0].is_ocr is True
    assert "iFreelance Pro" in pages[0].text
    assert captured_bytes and captured_bytes[0].startswith(b"\x89PNG")