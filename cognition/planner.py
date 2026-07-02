"""
cognition/planner.py — Task decomposition into executable steps.

Upgraded: planner now receives the reasoner's analysis so steps are
grounded in the actual sub-problems, not a blind re-analysis of the goal.
Falls back to planning from the raw goal when no reasoning is available.
"""

from core.brain import think_silent


def create_plan(goal: str, reasoning: str = "") -> str:
    context = f"Reasoning:\n{reasoning[:400]}\n\n" if reasoning else ""
    return think_silent(
        f"{context}"
        f"Write a numbered execution plan. Max 5 steps. Each step must be concrete and actionable.\n"
        f"Include the biggest risk for each step in parentheses.\n"
        f"Goal: {goal}\n"
        f"Steps:",
        level="internal",
    )
