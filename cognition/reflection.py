"""
cognition/reflection.py — Post-answer reflection. Silent, internal budget.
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
    return think_silent(
        f"Reflect on this turn. One sentence each:\n"
        f"1. Was the plan right?\n2. What was missed?\n3. Did the answer address the real question?\n"
        f"4. One lesson to remember.\n\n"
        f"Q: {question}\nPlan: {(plan or 'none')[:200]}\n"
        f"Answer: {answer[:400]}\nCritic: {(critic or 'none')[:150]}",
        level="internal",
    )
