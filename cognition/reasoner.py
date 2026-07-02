"""
cognition/reasoner.py — Pre-answer reasoning pass.

Upgraded prompt: forces the model to decompose the question into
sub-problems, identify what knowledge is actually needed, and flag
potential failure modes before the answer is written.

This structured decomposition gives the final answer prompt far better
signal than a free-form "analyse this" instruction.
"""

from core.brain import think_silent


def reason(task: str) -> str:
    return think_silent(
        f"Decompose this task before answering.\n"
        f"1. Core question (one sentence)\n"
        f"2. Sub-problems (bullet list, max 4)\n"
        f"3. Key facts/knowledge needed\n"
        f"4. Likely failure modes or edge cases\n"
        f"5. Best approach (one sentence)\n"
        f"Task: {task}\n"
        f"Analysis:",
        level="internal",
    )
