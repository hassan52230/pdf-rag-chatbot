"""Read text out of PDF files, page by page."""

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class Page:
    text: str
    source: str  # file name, shown to users in citations
    page: int  # 1-based page number


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=\w)", "", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def load_pdf(path: Union[str, Path]) -> List[Page]:
    """Extract the text of every page that has any. Scanned (image-only) pages come back empty."""
    path = Path(path)
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            logger.warning("Skipping password-protected PDF: %s", path.name)
            return []

    pages = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = _clean(page.extract_text() or "")
        except Exception as exc:  # a single broken page shouldn't stop the file
            logger.warning("Could not read page %d of %s: %s", number, path.name, exc)
            continue
        if text:
            pages.append(Page(text=text, source=path.name, page=number))
    return pages


def find_pdfs(path: Union[str, Path]) -> List[Path]:
    """Return one PDF, or every PDF inside a folder (recursively)."""
    path = Path(path)
    if path.is_file():
        return [path] if path.suffix.lower() == ".pdf" else []
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")


def file_hash(path: Union[str, Path]) -> str:
    """SHA-256 of the file, used to skip PDFs that are already indexed and unchanged."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
