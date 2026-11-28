"""Split page text into overlapping chunks that fit nicely in an embedding.

The splitter prefers natural boundaries: paragraphs first, then lines, then
sentences, then words. Neighbouring chunks share ``overlap`` characters so a
fact that sits on a boundary still appears whole in at least one chunk.
"""

from dataclasses import dataclass
from typing import List

from .loader import Page

SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    chunk_index: int  # position of this chunk within its page

    @property
    def id(self) -> str:
        return f"{self.source}::p{self.page}::c{self.chunk_index}"


def _split_pieces(text: str, size: int, separators: List[str]) -> List[str]:
    """Break text into pieces no longer than ``size``, using the coarsest separator possible."""
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        parts = text.split(sep)
        pieces: List[str] = []
        for j, part in enumerate(parts):
            piece = part + (sep if j < len(parts) - 1 else "")
            if len(piece) > size:
                pieces.extend(_split_pieces(piece, size, separators[i + 1 :]))
            elif piece:
                pieces.append(piece)
        return pieces
    # No separator left (e.g. one giant word): hard cut.
    return [text[k : k + size] for k in range(0, len(text), size)]


def split_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into chunks of at most ``chunk_size`` characters with ``overlap`` shared characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: List[str] = []
    current: List[str] = []
    length = 0
    for piece in _split_pieces(text, chunk_size, SEPARATORS):
        if current and length + len(piece) > chunk_size:
            chunks.append("".join(current).strip())
            # Keep the tail of the previous chunk as overlap for the next one.
            while current and (length > overlap or length + len(piece) > chunk_size):
                length -= len(current.pop(0))
        current.append(piece)
        length += len(piece)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def chunk_pages(pages: List[Page], chunk_size: int = 1000, overlap: int = 200) -> List[Chunk]:
    """Chunk each page separately so every chunk keeps an exact page number for citations."""
    chunks = []
    for page in pages:
        for index, text in enumerate(split_text(page.text, chunk_size, overlap)):
            chunks.append(Chunk(text=text, source=page.source, page=page.page, chunk_index=index))
    return chunks
