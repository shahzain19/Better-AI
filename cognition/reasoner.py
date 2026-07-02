"""
cognition/reasoner.py — Pre-answer reasoning pass. Silent, internal budget.
"""

from core.brain import think_silent


def reason(task: str) -> str:
    return think_silent(
        f"Analyse this task before answering. What is the real goal? "
        f"What knowledge is needed? Best approach? Key risks? Be concise.\nTask: {task}\nAnalysis:",
        level="internal",
    )
