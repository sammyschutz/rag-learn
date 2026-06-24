"""The vector store — Stage 1 (part b: store) and Stage 2 (retrieve).

`VectorStore` is the seam between the RAG pipeline and whatever database holds
the vectors. The pipeline only ever calls these four methods, so swapping Chroma
for a hosted DB later means writing one new class — nothing else changes.
See README "Transitioning to a hosted vector DB".
"""
import logging
from typing import Protocol

import chromadb
from chromadb.utils import embedding_functions

log = logging.getLogger("rag.store")

# One retrieved result: the chunk text, its metadata, and the distance (lower = closer).
Hit = tuple[str, dict, float]


class VectorStore(Protocol):
    def reset(self) -> None: ...
    def add(self, ids: list[str], documents: list[str], metadatas: list[dict]) -> None: ...
    def query(self, text: str, k: int) -> list[Hit]: ...
    def count(self) -> int: ...


class ChromaStore:
    """Embedded, on-disk vector store. Chroma also does the embedding for us."""

    def __init__(self, db_path: str, collection_name: str, embed_model: str):
        log.debug("[STORE] opening Chroma at '%s' (embed model: %s)", db_path, embed_model)
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection_name = collection_name
        # Chroma calls sentence-transformers under the hood at add/query time.
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embed_model
        )
        self.collection = self._get_collection()

    def _get_collection(self):
        return self.client.get_or_create_collection(
            self.collection_name, embedding_function=self.embed_fn
        )

    def reset(self) -> None:
        """Drop and recreate the collection — a clean slate for re-indexing."""
        log.debug("[STORE] dropping + recreating collection '%s'", self.collection_name)
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass  # didn't exist yet
        self.collection = self._get_collection()

    def add(self, ids: list[str], documents: list[str], metadatas: list[dict]) -> None:
        log.debug("[STORE] embedding + adding %d vector(s)", len(ids))
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)

    def query(self, text: str, k: int) -> list[Hit]:
        log.debug("[STORE] embedding query + searching for top %d", k)
        res = self.collection.query(query_texts=[text], n_results=k)
        # Chroma returns lists-of-lists (one inner list per query); we sent one query.
        return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))

    def count(self) -> int:
        return self.collection.count()
