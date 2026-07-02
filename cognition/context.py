"""
cognition/context.py — Assembles and compresses context only when needed.
"""

from core.brain import think_silent
from config.settings import MAX_CONTEXT_CHARS


class ContextManager:

    def __init__(self, max_chars: int = MAX_CONTEXT_CHARS):
        self.max_chars = max_chars

    def compress(self, text: str) -> str:
        if not text or len(text) <= self.max_chars:
            return text
        return think_silent(
            f"Compress: keep facts, technical details, decisions. Remove filler.\n"
            f"Context: {text}\nCompressed:",
            level="internal",
        )

    def build(
        self,
        question: str,
        memory: list[str] | None = None,
        plan: str = "",
        reasoning: str = "",
    ) -> str:
        parts = [f"TASK: {question}"]
        if memory:
            parts.append("MEMORY: " + " | ".join(memory))
        if plan:
            parts.append(f"PLAN: {plan}")
        if reasoning:
            parts.append(f"REASONING: {reasoning}")
        return self.compress("\n".join(parts))
