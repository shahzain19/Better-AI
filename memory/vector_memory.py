"""
memory/vector_memory.py — Persistent semantic memory via ChromaDB.

Fixes vs original:
  • ID collision bug fixed — uses collection.count() + uuid fallback.
  • Encoder loaded once at class init (not per call).
  • recall() guards against empty collection.
"""

import uuid
import chromadb
from sentence_transformers import SentenceTransformer
from config.settings import VECTOR_DB_PATH, MEMORY_RECALL_K, EMBED_MODEL


class VectorMemory:

    def __init__(self):
        self.encoder = SentenceTransformer(EMBED_MODEL)
        self.client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
        self.collection = self.client.get_or_create_collection("aeromind_memory")

    def _embed(self, text: str) -> list[float]:
        return self.encoder.encode(text).tolist()

    def remember(self, text: str) -> None:
        # Use a UUID to guarantee uniqueness even across sessions
        doc_id = str(uuid.uuid4())
        self.collection.add(
            ids=[doc_id],
            embeddings=[self._embed(text)],
            documents=[text],
        )

    def recall(self, query: str, k: int = MEMORY_RECALL_K) -> list[str]:
        total = self.collection.count()
        if total == 0:
            return []

        n = min(k, total)
        results = self.collection.query(
            query_embeddings=[self._embed(query)],
            n_results=n,
        )
        return results["documents"][0]
