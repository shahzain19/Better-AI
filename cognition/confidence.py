"""
cognition/confidence.py — Scores answer reliability.

Upgraded: uses the critic output when available (avoids re-reading the
answer blind) and scores along 3 axes — factual, complete, clear — so
the retry module can target the weakest dimension rather than just
retrying blindly.
"""

from core.brain import think_silent


def check(answer: str, critic_out: str = "") -> str:
    critic_context = (
        f"Critic findings:\n{critic_out[:300]}\n\n" if critic_out else ""
    )
    return think_silent(
        f"{critic_context}"
        f"Score this answer on three axes (0-100 each):\n"
        f"- factual: how likely is it to be factually correct?\n"
        f"- complete: does it fully address the question?\n"
        f"- clear: is it clearly explained?\n\n"
        f"Answer: {answer[:500]}\n\n"
        f"Return exactly: confidence: <avg> | factual: <n> | complete: <n> | clear: <n> | issues: <one line>",
        level="internal",
    )
