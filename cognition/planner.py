"""
cognition/planner.py — Breaks a goal into numbered steps.
Silent + internal budget — concise prompt for 1.5B model.
"""

from core.brain import think_silent


def create_plan(goal: str) -> str:
    return think_silent(
        f"Create a numbered engineering plan (max 6 steps, include risks).\nGoal: {goal}\nSteps:",
        level="internal",
    )
