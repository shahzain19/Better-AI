"""
cognition/token_budget.py — Adaptive compute allocation (v0.6)

Research Problem 3: Token Waste
Research Problem 6: Static pipelines

Upgrade: instead of fixed per-tier token caps, the budget is now
estimated from the actual question before generation begins.

The estimate feeds directly into brain._call() as num_predict,
so the model stops generating at a realistic point — not the max.

Example:
  "What is TCP?" → estimated ~80 tokens (factual, short)
  "Design a rate limiter" → estimated ~400 tokens (complex, multi-part)

Both use the same 'complex' tier for module activation but get
very different token budgets for generation.
"""

from cognition.output_budget import estimate, estimate_from_plan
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


def decide(schedule_plan: dict, question: str = "", plan_text: str = "") -> dict:
    """
    Derive budget from scheduler plan + adaptive output estimation.

    Args:
        schedule_plan: from scheduler.schedule()
        question: raw user input (enables adaptive estimation)
        plan_text: planner output (used for plan-aware estimation)
    """
    difficulty = _MODE_TO_DIFFICULTY.get(schedule_plan.get("mode", "fast"), "simple")
    budget = dict(_BUDGETS[difficulty])
    level    = budget["level"]
    category = schedule_plan.get("category", "general")

    if question:
        if plan_text:
            # Plan-aware: estimate from step count
            adaptive = estimate_from_plan(plan_text, level)
        else:
            adaptive = estimate(question, level, category)

        # Use the adaptive estimate instead of the static cap.
        # Never exceed the tier ceiling.
        budget["max_tokens"] = min(adaptive, budget["max_tokens"])

    return budget
