"""RAG chatbot over PDF documents: chunking, ChromaDB embeddings, grounded OpenAI answers."""

from .chatbot import Answer, RAGChatbot
from .chunker import Chunk, chunk_pages, split_text
from .ingest import IngestReport, ingest_path
from .loader import Page, load_pdf
from .vector_store import SearchResult, VectorStore, openai_embedder

__all__ = [
    "Answer",
    "Chunk",
    "IngestReport",
    "Page",
    "RAGChatbot",
    "SearchResult",
    "VectorStore",
    "build_chatbot",
    "build_store",
    "chunk_pages",
    "ingest_path",
    "load_pdf",
    "openai_embedder",
    "split_text",
]


def _openai_client():
    import config
    from openai import OpenAI

    key = config.get_api_key()
    if not key:
        raise ValueError(
            "OpenAI API key is missing. Set OPENAI_API_KEY in config.py, in a .env file, "
            "or as an environment variable."
        )
    return OpenAI(api_key=key)


def build_store(client=None) -> VectorStore:
    """Create the ChromaDB store using settings from config.py."""
    import config

    client = client or _openai_client()
    return VectorStore(config.CHROMA_DIR, config.COLLECTION_NAME, openai_embedder(client, config.EMBEDDING_MODEL))


def build_chatbot() -> RAGChatbot:
    """Create a ready-to-use chatbot using settings from config.py."""
    import config

    client = _openai_client()
    return RAGChatbot(
        store=build_store(client),
        client=client,
        model=config.CHAT_MODEL,
        top_k=config.TOP_K,
        min_score=config.MIN_SCORE,
        temperature=config.TEMPERATURE,
        history_turns=config.HISTORY_TURNS,
        rewrite_followups=config.REWRITE_FOLLOWUPS,
    )
