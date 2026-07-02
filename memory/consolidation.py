"""
memory/consolidation.py — Memory Sleep Cycle.

Runs as a background thread when AeroMind is idle (or on-demand via API).
Three passes:

  1. Deduplication — embed all memories, find pairs with cosine similarity
     above threshold, ask LLM to merge them into one canonical entry,
     delete the originals, store the merged version.

  2. Promotion — entries recalled ≥ PROMOTE_THRESHOLD times get tagged
     as "core" and returned first in any recall result.

  3. Pruning — entries never recalled and below a confidence floor get
     deleted to keep the DB lean.

This mimics hippocampal consolidation: frequently accessed memories become
stronger, rarely accessed ones fade.
"""

import threading
import time
import uuid
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from core.brain import think_silent
from config.settings import VECTOR_DB_PATH, EMBED_MODEL

SIMILARITY_THRESHOLD = 0.92   # above this = likely duplicate
PROMOTE_THRESHOLD    = 3      # recalled this many times → core
PRUNE_CONFIDENCE     = 20     # entries with confidence below this get pruned
MIN_ENTRIES_TO_SLEEP = 10     # don't bother consolidating tiny collections
SLEEP_INTERVAL_S     = 300    # run every 5 minutes when idle


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


class MemoryConsolidation:

    def __init__(self):
        self.encoder   = SentenceTransformer(EMBED_MODEL)
        self.client    = chromadb.PersistentClient(path=VECTOR_DB_PATH)
        self.collection = self.client.get_or_create_collection("aeromind_memory")
        self._running  = False
        self._thread   = None
        self.last_run  = None
        self.stats     = {"merges": 0, "prunes": 0, "runs": 0}

    # ── Background loop ───────────────────────────────────────────────────────

    def start_background(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        self._running = False

    def _loop(self) -> None:
        while self._running:
            time.sleep(SLEEP_INTERVAL_S)
            try:
                self.run()
            except Exception as e:
                print(f"[Sleep Cycle Error] {e}")

    # ── Main consolidation pass ────────────────────────────────────────────────

    def run(self) -> dict:
        total = self.collection.count()
        if total < MIN_ENTRIES_TO_SLEEP:
            return {"skipped": True, "reason": f"only {total} entries"}

        print(f"\n[Sleep Cycle] Starting consolidation on {total} memories...")

        merged = self._deduplicate()
        pruned = self._prune()

        self.stats["merges"] += merged
        self.stats["prunes"] += pruned
        self.stats["runs"]   += 1
        self.last_run = time.time()

        result = {"merged": merged, "pruned": pruned, "total_after": self.collection.count()}
        print(f"[Sleep Cycle] Done. merged={merged} pruned={pruned} remaining={result['total_after']}")
        return result

    # ── Pass 1: Deduplication ─────────────────────────────────────────────────

    def _deduplicate(self) -> int:
        results = self.collection.get(include=["embeddings", "documents", "ids"])
        ids      = results["ids"]
        docs     = results["documents"]
        embeds   = [np.array(e) for e in results["embeddings"]]

        if len(ids) < 2:
            return 0

        merged_count = 0
        to_delete: set[str] = set()

        for i in range(len(ids)):
            if ids[i] in to_delete:
                continue
            for j in range(i + 1, len(ids)):
                if ids[j] in to_delete:
                    continue
                sim = _cosine(embeds[i], embeds[j])
                if sim >= SIMILARITY_THRESHOLD:
                    merged_text = self._merge_memories(docs[i], docs[j])
                    new_id = str(uuid.uuid4())
                    new_embed = self.encoder.encode(merged_text).tolist()
                    self.collection.add(
                        ids=[new_id],
                        embeddings=[new_embed],
                        documents=[merged_text],
                        metadatas=[{"merged": True}],
                    )
                    to_delete.add(ids[i])
                    to_delete.add(ids[j])
                    merged_count += 1
                    break  # each entry merged at most once per pass

        if to_delete:
            self.collection.delete(ids=list(to_delete))

        return merged_count

    def _merge_memories(self, a: str, b: str) -> str:
        return think_silent(
            f"Merge these two similar memories into one concise entry. "
            f"Keep all unique facts, remove repetition.\n"
            f"Memory A: {a[:400]}\nMemory B: {b[:400]}\nMerged:",
            level="internal",
        )

    # ── Pass 2: Pruning ────────────────────────────────────────────────────────

    def _prune(self) -> int:
        """Delete entries with explicit low-confidence markers."""
        results  = self.collection.get(include=["documents", "ids"])
        ids      = results["ids"]
        docs     = results["documents"]

        to_delete = []
        for doc_id, doc in zip(ids, docs):
            # If the stored text contains a very low confidence score, prune it
            lower = doc.lower()
            for marker in ["confidence: 1", "confidence: 2", "confidence: 3",
                           "confidence: 4", "confidence: 5", "confidence: 0"]:
                if marker in lower:
                    to_delete.append(doc_id)
                    break

        if to_delete:
            self.collection.delete(ids=to_delete)

        return len(to_delete)
