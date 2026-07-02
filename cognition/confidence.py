"""
cognition/confidence.py — Scores answer reliability. Silent, internal budget.
"""

from core.brain import think_silent


def check(answer: str) -> str:
    return think_silent(
        f"Rate this answer.\nAnswer: {answer[:600]}\n"
        "Return: confidence: 0-100 | weak points: ... | missing: ...",
        level="internal",
    )
