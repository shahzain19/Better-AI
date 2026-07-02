"""
memory/session.py — Rolling session memory (v0.7)

R9 / P2 upgrades:
  1. Extractive compression — replaces the LLM summarisation call with a
     deterministic sentence-scoring algorithm (TF-IDF-style term frequency).
     Cuts the most important sentences from the raw history, no model needed.
     Eliminates one LLM call every time the session grows past RAW_LIMIT.

  2. Async compression — compression runs in a background thread so it never
     blocks the turn-return path. The caller gets back immediately; the
     summary is ready by the next turn.

  3. Smarter truncation — recent turns are truncated at word boundaries
     rather than char boundaries, producing cleaner injected context.
"""

import re
import threading
from collections import Counter


RAW_LIMIT  = 2500   # compress when raw history exceeds this (chars)
KEEP_TURNS = 3      # always keep the last N turns verbatim
SUMMARY_SENTENCES = 6   # how many sentences to keep in the compressed summary


# ── Extractive summariser (zero LLM calls) ────────────────────────────────────

def _extractive_summary(text: str, n_sentences: int = SUMMARY_SENTENCES) -> str:
    """
    Keep the N highest-scoring sentences from text.
    Score = sum of TF scores of the sentence's content words.
    No model, no network call — pure Python.
    """
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.split()) >= 4]

    if len(sentences) <= n_sentences:
        return text.strip()

    # Build term-frequency table across all sentences
    stop = {
        "a","an","the","is","are","was","were","be","to","of","in","for",
        "on","with","and","or","but","not","i","me","my","you","it","this",
        "that","we","they","he","she","at","by","from","as","do","did",
        "have","has","had","will","would","could","should","also","just",
    }
    all_words: list[str] = []
    for s in sentences:
        all_words += [w.lower() for w in re.findall(r"\b\w+\b", s) if w.lower() not in stop]
    tf = Counter(all_words)

    # Score each sentence
    def score(s: str) -> float:
        words = [w.lower() for w in re.findall(r"\b\w+\b", s) if w.lower() not in stop]
        if not words:
            return 0.0
        return sum(tf[w] for w in words) / len(words)

    ranked = sorted(enumerate(sentences), key=lambda x: score(x[1]), reverse=True)
    # Keep top-N, restore original order
    top_indices = sorted(i for i, _ in ranked[:n_sentences])
    return " ".join(sentences[i] for i in top_indices)


class SessionMemory:

    def __init__(self):
        self._summary: str = ""
        self._turns: list[dict] = []
        self._lock = threading.Lock()
        self._compress_thread: threading.Thread | None = None

    # ── Write ─────────────────────────────────────────────────────────────────

    def add_turn(self, user: str, answer: str) -> None:
        with self._lock:
            self._turns.append({"user": user, "answer": answer})

        # Fire compression in background — never blocks the caller
        if self._raw_size() > RAW_LIMIT:
            if self._compress_thread is None or not self._compress_thread.is_alive():
                self._compress_thread = threading.Thread(
                    target=self._compress, daemon=True
                )
                self._compress_thread.start()

    # ── Compression (runs in background thread) ───────────────────────────────

    def _raw_size(self) -> int:
        return sum(len(t["user"]) + len(t["answer"]) for t in self._turns)

    def _compress(self) -> None:
        with self._lock:
            if len(self._turns) <= KEEP_TURNS:
                return

            to_compress = self._turns[:-KEEP_TURNS]
            self._turns = self._turns[-KEEP_TURNS:]

            if not to_compress:
                return

            raw = "\n".join(
                f"User: {t['user']} AeroMind: {t['answer'][:300]}"
                for t in to_compress
            )

        # Extractive summary — no LLM call
        new_summary_text = _extractive_summary(
            (self._summary + "\n" + raw).strip()
        )

        with self._lock:
            self._summary = new_summary_text

    # ── Read ──────────────────────────────────────────────────────────────────

    def build(self) -> str:
        with self._lock:
            parts = []
            if self._summary:
                parts.append(f"[Summary]\n{self._summary}")
            if self._turns:
                recent = "\n\n".join(
                    f"You: {t['user']}\nAeroMind: {_first_n_words(t['answer'], 60)}"
                    for t in self._turns[-KEEP_TURNS:]
                )
                parts.append(f"[Recent]\n{recent}")
            return "\n\n".join(parts)

    def is_empty(self) -> bool:
        return not self._summary and not self._turns

    def turn_count(self) -> int:
        return len(self._turns)


def _first_n_words(text: str, n: int) -> str:
    words = text.split()
    if len(words) <= n:
        return text
    return " ".join(words[:n]) + "…"
