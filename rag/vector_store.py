"""Store chunk embeddings in ChromaDB and search them by similarity."""

from dataclasses import dataclass
from typing import Callable, List

import chromadb

from .chunker import Chunk

# Any function that turns a list of texts into a list of vectors.
EmbedFn = Callable[[List[str]], List[List[float]]]

BATCH_SIZE = 100


def openai_embedder(client, model: str = "text-embedding-3-small") -> EmbedFn:
    """Create an embedding function backed by the OpenAI embeddings API."""

    def embed(texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = [t.replace("\n", " ") for t in texts[start : start + BATCH_SIZE]]
            response = client.embeddings.create(model=model, input=batch)
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return vectors

    return embed


@dataclass
class SearchResult:
    text: str
    source: str
    page: int
    score: float  # cosine similarity, 1.0 = identical


class VectorStore:
    """A persistent ChromaDB collection of PDF chunks."""

    def __init__(self, persist_dir: str, collection_name: str, embed_fn: EmbedFn):
        self.embed_fn = embed_fn
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self._get_collection()

    def _get_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    # -- indexing -----------------------------------------------------------
    def has_file(self, source: str, file_hash: str) -> bool:
        """True if this exact version of the file is already indexed."""
        found = self.collection.get(
            where={"$and": [{"source": source}, {"file_hash": file_hash}]}, limit=1
        )
        return bool(found["ids"])

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def add_chunks(self, chunks: List[Chunk], file_hash: str) -> int:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=self.embed_fn([c.text for c in batch]),
                metadatas=[
                    {"source": c.source, "page": c.page, "chunk_index": c.chunk_index, "file_hash": file_hash}
                    for c in batch
                ],
            )
        return len(chunks)

    # -- querying -----------------------------------------------------------
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        total = self.count()
        if total == 0:
            return []
        result = self.collection.query(
            query_embeddings=self.embed_fn([query]),
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchResult(text=doc, source=meta["source"], page=int(meta["page"]), score=round(1 - dist, 4))
            for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
        ]

    def count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> List[str]:
        metadatas = self.collection.get(include=["metadatas"])["metadatas"] or []
        return sorted({m["source"] for m in metadatas})

    def reset(self) -> None:
        """Delete every indexed chunk."""
        self.client.delete_collection(self.collection_name)
        self.collection = self._get_collection()
