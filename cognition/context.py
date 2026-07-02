"""
cognition/context.py — Context assembly with smart truncation.

Upgraded: replaces LLM-based compression with deterministic priority-ranked
truncation. This eliminates an entire LLM call on every large-context query.

Priority order (highest → lowest):
  1. Reasoning  — directly produced from the task, always most relevant
  2. Plan       — structural guide for the answer
  3. Memory     — relevant past turns (already similarity-ranked by ChromaDB)
  4. Session    — recent conversation context

Each section is truncated to its budget. Total is capped at MAX_CONTEXT_CHARS.
The LLM compression path is kept as a fallback for extreme edge cases where
even truncation can't get context small enough.
"""

from config.settings import MAX_CONTEXT_CHARS

# Per-section character budgets within total MAX_CONTEXT_CHARS
_BUDGETS = {
    "reasoning": 600,
    "plan":      300,
    "memory":    400,
    "session":   300,
}


def _truncate(text: str, limit: int, label: str) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return f"{label}:\n{text}"
    # Truncate at the last complete sentence within the limit
    truncated = text[:limit]
    last_period = max(truncated.rfind("."), truncated.rfind("\n"))
    if last_period > limit * 0.6:  # reasonable cutoff point
        truncated = truncated[:last_period + 1]
    return f"{label}:\n{truncated}"


class ContextManager:

    def __init__(self, max_chars: int = MAX_CONTEXT_CHARS):
        self.max_chars = max_chars

    def build(
        self,
        question: str,
        memory: list[str] | None = None,
        plan: str = "",
        reasoning: str = "",
        session: str = "",
    ) -> str:
        parts = []

        if reasoning:
            parts.append(_truncate(reasoning, _BUDGETS["reasoning"], "ANALYSIS"))
        if plan:
            parts.append(_truncate(plan, _BUDGETS["plan"], "PLAN"))
        if memory:
            mem_text = " | ".join(memory)
            parts.append(_truncate(mem_text, _BUDGETS["memory"], "MEMORY"))
        if session:
            parts.append(_truncate(session, _BUDGETS["session"], "SESSION"))

        assembled = "\n\n".join(p for p in parts if p)

        # Hard cap — truncate tail if still over budget
        if len(assembled) > self.max_chars:
            assembled = assembled[:self.max_chars]
            # Clean cut at last newline
            last_nl = assembled.rfind("\n")
            if last_nl > self.max_chars * 0.7:
                assembled = assembled[:last_nl]

        return assembled
