"""
memory/session.py — Rolling session memory with automatic compression.

Keeps a running summary of the current conversation so AeroMind
remembers what was said earlier in the same session without
ballooning the prompt with raw history.

Flow:
  1. After each turn, append (user, answer) to the turn log.
  2. If raw history grows past RAW_LIMIT chars, compress it to a summary
     via one LLM call and discard the raw log.
  3. build() returns: compressed_summary + last N raw turns
     — enough context for multi-turn coherence.
"""

from core.brain import think_silent

RAW_LIMIT  = 3000   # compress when raw history exceeds this
KEEP_TURNS = 3      # always keep last N turns raw (even after compression)


class SessionMemory:

    def __init__(self):
        self._summary: str = ""          # compressed older turns
        self._turns: list[dict] = []     # recent raw turns

    # ── Write ─────────────────────────────────────────────────────────────────

    def add_turn(self, user: str, answer: str) -> None:
        self._turns.append({"user": user, "answer": answer})
        self._maybe_compress()

    # ── Compression ───────────────────────────────────────────────────────────

    def _raw_size(self) -> int:
        return sum(len(t["user"]) + len(t["answer"]) for t in self._turns)

    def _maybe_compress(self) -> None:
        if self._raw_size() <= RAW_LIMIT:
            return

        # Keep the last KEEP_TURNS turns raw; compress the rest
        to_compress = self._turns[:-KEEP_TURNS]
        self._turns  = self._turns[-KEEP_TURNS:]

        if not to_compress:
            return

        raw = "\n\n".join(
            f"User: {t['user']}\nAeroMind: {t['answer'][:400]}"
            for t in to_compress
        )

        new_summary = think_silent(f"""Compress this conversation history into a concise summary.

Keep: key topics, decisions, facts established, user preferences, open questions.
Remove: filler, repetition, verbose answers.

Previous summary:
{self._summary}

New turns to add:
{raw}

Updated summary:""")

        self._summary = new_summary

    # ── Read ──────────────────────────────────────────────────────────────────

    def build(self) -> str:
        """Return context string to inject into the prompt."""
        parts = []

        if self._summary:
            parts.append(f"[Earlier in this session]\n{self._summary}")

        if self._turns:
            recent = "\n\n".join(
                f"User: {t['user']}\nAeroMind: {t['answer'][:300]}..."
                for t in self._turns
            )
            parts.append(f"[Recent turns]\n{recent}")

        return "\n\n".join(parts)

    def is_empty(self) -> bool:
        return not self._summary and not self._turns

    def turn_count(self) -> int:
        return len(self._turns)
