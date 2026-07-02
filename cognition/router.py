"""
cognition/router.py — Classifies the task type with a single silent LLM call.
Prompt is minimal — the 1.5B model only needs one word back.
"""

from core.brain import think_silent

CATEGORIES = ("engineering", "coding", "science", "creative", "general")
_CATS_STR   = ", ".join(CATEGORIES)


def classify(question: str) -> str:
    result = think_silent(
        f"Classify into one of: {_CATS_STR}\nTask: {question}\nOne word:",
        level="internal",
    ).strip().lower()

    for cat in CATEGORIES:
        if cat in result:
            return cat
    return "general"
