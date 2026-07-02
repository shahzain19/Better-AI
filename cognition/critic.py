"""
cognition/critic.py — Self-review pass. Silent, internal budget.
"""

from core.brain import think_silent


def critique(answer: str) -> str:
    return think_silent(
        f"Find mistakes, missing info, or unrealistic assumptions in this answer. Be concise.\n"
        f"Answer: {answer[:600]}\nIssues:",
        level="internal",
    )
