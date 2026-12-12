"""
Page-bounded text chunking with overlap and citation metadata.

Each page is chunked independently so a single chunk never mixes content
from two different pages.
"""

from dataclasses import dataclass

from loaders import PageContent

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


@dataclass(frozen=True)
class Chunk:
    """A single text chunk along with its citation metadata."""

    text: str
    source_file: str
    page: int
    chunk_id: str

    @property
    def metadata(self) -> dict[str, str | int]:
        """Return metadata dictionary formatted for ChromaDB storage."""
        return {
            "source_file": self.source_file,
            "page": self.page,
            "chunk_id": self.chunk_id,
        }


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Find a clean boundary (paragraph, sentence, or space) near target_end."""
    if target_end >= len(text):
        return len(text)

    min_pos = start + int((target_end - start) * 0.75)

    for sep in ("\n\n", "\n", ". ", " "):
        idx = text.rfind(sep, min_pos, target_end)
        if idx != -1:
            return idx + len(sep)

    return target_end


def _split_single_page(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split one page's text into overlapping, non-empty chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        target_end = min(start + chunk_size, length)
        end = _find_split_point(cleaned, start, target_end)

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        # Step back by overlap while guaranteeing forward progress
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_pages(
    pages: list[PageContent],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split a list of pages into overlapping chunks without crossing pages.

    Args:
        pages: Page-numbered text extracted by ``loaders.load_document``.
        chunk_size: Target maximum length of each chunk in characters.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of ``Chunk`` objects with ``{source_file, page, chunk_id}`` metadata.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    all_chunks: list[Chunk] = []

    for page_item in pages:
        pieces = _split_single_page(page_item.text, chunk_size, chunk_overlap)
        for idx, piece in enumerate(pieces, start=1):
            chunk_id = f"{page_item.source_file}::p{page_item.page}::c{idx}"
            all_chunks.append(
                Chunk(
                    text=piece,
                    source_file=page_item.source_file,
                    page=page_item.page,
                    chunk_id=chunk_id,
                )
            )

    return all_chunks