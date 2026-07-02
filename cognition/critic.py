"""
cognition/critic.py — Structured self-review pass.

Upgraded: instead of a free-form "find mistakes" prompt, the critic
now checks specific failure dimensions a 1.5B model is prone to:
factual errors, completeness gaps, false confidence, and unsupported claims.
Returns structured output the retry module can act on directly.
"""

from core.brain import think_silent


def critique(answer: str) -> str:
    return think_silent(
        f"Review this answer against these failure modes:\n"
        f"1. Factual errors or unsupported claims\n"
        f"2. Missing critical information\n"
        f"3. Overly confident statements without justification\n"
        f"4. Logical inconsistencies\n"
        f"5. Assumptions presented as facts\n\n"
        f"Answer: {answer[:700]}\n\n"
        f"For each issue found write: [ISSUE] description. "
        f"If none found write: [OK]",
        level="internal",
    )
