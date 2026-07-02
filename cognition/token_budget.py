"""
cognition/token_budget.py — Decides compute allocation for a task.

Optimisation: reuses the router category already computed by scheduler
so we skip a second LLM call (the original made a separate classify call).
"""

from config.settings import TOKENS_SIMPLE, TOKENS_MEDIUM, TOKENS_COMPLEX


_BUDGETS = {
    "simple":  {"level": "simple",  "max_tokens": TOKENS_SIMPLE,  "reasoning": False, "memory": False, "critic": False},
    "medium":  {"level": "medium",  "max_tokens": TOKENS_MEDIUM,  "reasoning": True,  "memory": True,  "critic": False},
    "complex": {"level": "complex", "max_tokens": TOKENS_COMPLEX, "reasoning": True,  "memory": True,  "critic": True},
}

_MODE_TO_DIFFICULTY = {
    "fast":   "simple",
    "medium": "medium",
    "deep":   "complex",
}


def decide(schedule_plan: dict) -> dict:
    """
    Derive budget from the scheduler plan instead of firing another LLM call.
    The scheduler mode already encodes difficulty: fast→simple, medium→medium, deep→complex.
    """
    difficulty = _MODE_TO_DIFFICULTY.get(schedule_plan.get("mode", "fast"), "simple")
    return _BUDGETS[difficulty]
