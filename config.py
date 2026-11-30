"""Project configuration.

Put your OpenAI API key in OPENAI_API_KEY below, or leave it empty and set the
OPENAI_API_KEY environment variable (or a .env file) instead.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# OpenAI API key — intentionally left empty. Paste your key here, or use .env.
# Never commit a real key to GitHub.
# ---------------------------------------------------------------------------
OPENAI_API_KEY = ""

# Models
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))

# Chunking (sizes are in characters)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))
# Excerpts less similar than this (cosine, 0-1) are ignored. If none are left, the bot says it
# couldn't find the answer without calling the LLM. Set to 0 to always use the top results.
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.2"))
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "3"))
# Rewrite follow-up questions ("what about the second one?") into standalone
# questions before searching, so retrieval still finds the right chunks.
REWRITE_FOLLOWUPS = os.getenv("REWRITE_FOLLOWUPS", "true").lower() != "false"

# Storage
DOCS_DIR = os.getenv("DOCS_DIR", "data/docs")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "pdf_documents")


def get_api_key() -> str:
    """Return the key from this file first, then from the environment."""
    return OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")
