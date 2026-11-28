"""Index PDF documents into ChromaDB.

Examples:
    python ingest.py                     # index everything in data/docs
    python ingest.py path/to/handbook.pdf
    python ingest.py --force             # re-index even unchanged files
    python ingest.py --reset             # wipe the index first
    python ingest.py --list              # show indexed documents
"""

import argparse
import sys

import config
from rag import build_store, ingest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Index PDFs for the RAG chatbot.")
    parser.add_argument("path", nargs="?", default=config.DOCS_DIR, help="A PDF file or a folder of PDFs.")
    parser.add_argument("--force", action="store_true", help="Re-index files even if unchanged.")
    parser.add_argument("--reset", action="store_true", help="Delete the whole index before indexing.")
    parser.add_argument("--list", action="store_true", help="List indexed documents and exit.")
    args = parser.parse_args()

    try:
        store = build_store()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.list:
        sources = store.list_sources()
        print(f"{len(sources)} document(s), {store.count()} chunk(s) indexed:")
        for name in sources:
            print(f"  - {name}")
        return 0

    if args.reset:
        store.reset()
        print("Index cleared.")

    report = ingest_path(
        args.path, store, config.CHUNK_SIZE, config.CHUNK_OVERLAP, force=args.force, progress=print
    )
    total = len(report.indexed) + len(report.skipped) + len(report.empty) + len(report.failed)
    if total == 0:
        print(f"No PDF files found in '{args.path}'.")
        return 1
    print(
        f"\nDone: {len(report.indexed)} indexed ({report.chunks} chunks), "
        f"{len(report.skipped)} unchanged, {len(report.empty)} without text, {len(report.failed)} failed."
    )
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
