"""
cognition/reflection.py — Post-answer reflection for memory enrichment.

Upgraded: reflection output is now structured as a memory-optimised
summary rather than a free-form journal. This makes it useful as a
vector memory entry — it will surface in future similar queries and
actually help, rather than adding noise.

Only stored to memory when the turn had real reasoning (non-simple).
"""

from core.brain import think_silent


def reflect(
    question: str,
    plan: str,
    reasoning: str,
    answer: str,
    critic: str,
    confidence: str,
) -> str:
    issues = ""
    if critic and "[ISSUE]" in critic:
        issues = f"Issues found: {critic[:200]}\n"

    return think_silent(
        f"Create a memory-optimised summary of this Q&A turn.\n"
        f"Include: topic, key facts established, any corrections needed, lesson learned.\n"
        f"Format: one dense paragraph, no filler.\n\n"
        f"Q: {question}\n"
        f"A: {answer[:400]}\n"
        f"{issues}"
        f"Summary:",
        level="internal",
    )
