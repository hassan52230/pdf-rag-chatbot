"""Turn PDFs into searchable chunks: load -> chunk -> embed -> store."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Union

from .chunker import chunk_pages
from .loader import file_hash, find_pdfs, load_pdf
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class IngestReport:
    indexed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)  # unchanged since last run
    empty: List[str] = field(default_factory=list)  # no extractable text (scanned PDFs)
    failed: List[str] = field(default_factory=list)
    chunks: int = 0


def ingest_path(
    path: Union[str, Path],
    store: VectorStore,
    chunk_size: int = 1000,
    overlap: int = 200,
    force: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> IngestReport:
    """Index one PDF or every PDF in a folder. Unchanged files are skipped unless ``force``."""
    report = IngestReport()
    say = progress or (lambda msg: None)

    for pdf in find_pdfs(path):
        name = pdf.name
        try:
            digest = file_hash(pdf)
            if not force and store.has_file(name, digest):
                report.skipped.append(name)
                say(f"Skipped (unchanged): {name}")
                continue

            pages = load_pdf(pdf)
            store.delete_source(name)  # remove chunks from an older version of this file
            if not pages:
                report.empty.append(name)
                say(f"No text found (scanned PDF?): {name}")
                continue

            chunks = chunk_pages(pages, chunk_size, overlap)
            store.add_chunks(chunks, digest)
            report.indexed.append(name)
            report.chunks += len(chunks)
            say(f"Indexed: {name} ({len(pages)} pages, {len(chunks)} chunks)")
        except Exception as exc:  # keep going with the other files
            logger.exception("Failed to index %s", name)
            report.failed.append(name)
            say(f"Failed: {name} ({exc})")

    return report
