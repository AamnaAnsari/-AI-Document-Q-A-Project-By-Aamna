"""
Page-aware document loading for PDF and TXT files, with OCR fallback.

Extracts text per page using pypdf and falls back to rendering scanned
(image-only) PDF pages via pypdfium2 + an optional OCR callback (Gemini Vision).
"""

from collections.abc import Callable
from dataclasses import dataclass
import io
from typing import BinaryIO

import pypdfium2 as pdfium
from pypdf import PdfReader

from app_logger import get_logger

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
TXT_PSEUDO_PAGE_SIZE = 3_000
SUPPORTED_EXTENSIONS = (".pdf", ".txt")
MIN_TEXT_CHARS_FOR_NON_SCANNED = 20  # below this, treat PDF page as scanned
MAX_OCR_PAGES = 10  # safety cap to protect free-tier quota on huge scanned PDFs

logger = get_logger()


class DocumentLoadError(ValueError):
    """Raised when a file cannot be parsed or contains no readable text."""


@dataclass(frozen=True)
class PageContent:
    """Plain text extracted from a single page (or TXT pseudo-page)."""

    source_file: str
    page: int
    text: str
    is_ocr: bool = False


def _split_txt_into_pages(text: str, page_size: int = TXT_PSEUDO_PAGE_SIZE) -> list[str]:
    """Split a long TXT string into pseudo-pages without cutting words in half."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= page_size:
        return [cleaned]

    pages: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + page_size, length)
        if end < length:
            split_at = cleaned.rfind("\n\n", start, end)
            if split_at == -1:
                split_at = cleaned.rfind("\n", start, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start, end)
            if split_at > start:
                end = split_at

        segment = cleaned[start:end].strip()
        if segment:
            pages.append(segment)
        start = end

    return pages


def _read_raw_bytes(file_obj: BinaryIO) -> bytes:
    """Read raw bytes from a Streamlit UploadedFile or standard binary stream."""
    if hasattr(file_obj, "getvalue"):
        return file_obj.getvalue()
    file_obj.seek(0)
    return file_obj.read()


def _render_pdf_page_png(pdf_doc: pdfium.PdfDocument, page_index: int) -> bytes:
    """Render a 0-indexed PDF page to PNG bytes for vision OCR."""
    page = pdf_doc[page_index]
    bitmap = page.render(scale=2.0)  # ~144 DPI: crisp text, small payload
    pil_image = bitmap.to_pil()
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return buffer.getvalue()


def load_document(
    file_obj: BinaryIO,
    filename: str | None = None,
    ocr_fn: Callable[[bytes], str] | None = None,
) -> list[PageContent]:
    """Extract page-numbered text from a PDF or TXT file, with optional OCR fallback."""
    name = filename or getattr(file_obj, "name", "")
    lower_name = name.lower()

    if not lower_name.endswith(SUPPORTED_EXTENSIONS):
        raise DocumentLoadError(
            f"Unsupported file type for '{name}'. Please upload a PDF or TXT file."
        )

    if lower_name.endswith(".pdf"):
        raw_bytes = _read_raw_bytes(file_obj)
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
        except Exception as exc:
            logger.error("PDF parse failed | file=%s | error=%s", name, exc)
            raise DocumentLoadError(f"Could not read PDF file: {exc}") from exc

        pages: list[PageContent] = []
        pdfium_doc: pdfium.PdfDocument | None = None
        ocr_count = 0

        try:
            for page_num, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()

                # Trigger OCR only when extracted text is missing/minimal
                if len(text) < MIN_TEXT_CHARS_FOR_NON_SCANNED and ocr_fn is not None:
                    if ocr_count >= MAX_OCR_PAGES:
                        logger.warning(
                            "OCR page cap (%d) reached for %s; skipping remaining scanned pages",
                            MAX_OCR_PAGES,
                            name,
                        )
                        continue

                    if pdfium_doc is None:
                        pdfium_doc = pdfium.PdfDocument(raw_bytes)

                    try:
                        png_bytes = _render_pdf_page_png(pdfium_doc, page_num - 1)
                        ocr_text = ocr_fn(png_bytes).strip()
                        if ocr_text:
                            pages.append(
                                PageContent(
                                    source_file=name,
                                    page=page_num,
                                    text=ocr_text,
                                    is_ocr=True,
                                )
                            )
                            ocr_count += 1
                            continue
                    except Exception as exc:
                        logger.error(
                            "OCR failed | file=%s | page=%d | error=%s",
                            name,
                            page_num,
                            exc,
                        )

                if text:
                    pages.append(PageContent(source_file=name, page=page_num, text=text))
        finally:
            if pdfium_doc is not None:
                pdfium_doc.close()

        if not pages:
            raise DocumentLoadError(
                "No readable text found in this PDF (even after OCR)."
                if ocr_fn is not None
                else "No readable text found. Scanned (image-only) PDFs aren't supported."
            )
        return pages

    # Plain TXT handling
    try:
        raw_text = _read_raw_bytes(file_obj).decode("utf-8", errors="ignore")
    except Exception as exc:
        raise DocumentLoadError(f"Could not decode TXT file: {exc}") from exc

    txt_pages = _split_txt_into_pages(raw_text)
    if not txt_pages:
        raise DocumentLoadError("The uploaded TXT file is empty.")

    return [
        PageContent(source_file=name, page=idx, text=page_text)
        for idx, page_text in enumerate(txt_pages, start=1)
    ]


def combine_pages(pages: list[PageContent], max_chars: int | None = None) -> str:
    """Join all pages into one string for full-document summarization."""
    full_text = "\n\n".join(p.text for p in pages)
    if max_chars is not None and len(full_text) > max_chars:
        return full_text[:max_chars]
    return full_text