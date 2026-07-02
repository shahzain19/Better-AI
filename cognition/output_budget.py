"""
cognition/output_budget.py — Adaptive output budget estimation.

Research Problem 3: Token Waste
Research Problem 6: Every user gets the same pipeline

Instead of:
    max_tokens = 2000  (always)

This module estimates expected useful tokens BEFORE generation:
    expected = f(question_length, complexity, task_type)

The estimate is passed to num_predict so the model stops at a
realistic budget — not the maximum. For a "what is 2+2?" question
this means ~40 tokens instead of 2000, saving ~98% of generation.

Algorithm:
  1. Base estimate from input word count × complexity multiplier
  2. Adjusted by task signals (code → more, factual → less)
  3. Clamped to [floor, tier_ceiling]
  4. Tracked per (category, level) via EMA to improve over time
"""

import re
from config.settings import (
    OUTPUT_BUDGET_MULTIPLIERS,
    OUTPUT_BUDGET_MIN,
    OUTPUT_BUDGET_MAX,
    NUM_PREDICT,
)


# ── Signal detectors ──────────────────────────────────────────────────────────

_CODE_SIGNALS = re.compile(
    r"\b(write|implement|code|function|class|script|program|example)\b",
    re.IGNORECASE,
)
_LIST_SIGNALS = re.compile(
    r"\b(list|enumerate|steps?|explain each|differences?|compare|pros and cons)\b",
    re.IGNORECASE,
)
_SHORT_SIGNALS = re.compile(
    r"^(what is|who is|when (was|did|is)|where is|define|spell|translate|"
    r"what.s the (capital|population|meaning)|is .{1,30} (true|false|correct|wrong))",
    re.IGNORECASE,
)
_MATH_SIGNALS = re.compile(
    r"[\d\+\-\*/\^=]|\b(calculate|compute|solve|evaluate|simplify)\b",
    re.IGNORECASE,
)


def estimate(question: str, level: str, category: str = "general") -> int:
    """
    Estimate the number of tokens needed to answer this question.

    Returns an int to pass as num_predict.
    Lower = faster + cheaper. Never goes below OUTPUT_BUDGET_MIN.
    """
    q = question.strip()
    word_count = len(q.split())
    multiplier = OUTPUT_BUDGET_MULTIPLIERS.get(level, 3.0)
    ceiling    = OUTPUT_BUDGET_MAX.get(level, 800)
    hard_cap   = NUM_PREDICT.get(level, 256)

    # Base estimate from input length
    base = int(word_count * multiplier)

    # Signal adjustments
    if _SHORT_SIGNALS.match(q):
        base = min(base, 80)        # factual one-liners
    elif _MATH_SIGNALS.search(q) and level != "complex":
        base = min(base, 120)       # math: answer + brief explanation
    elif _CODE_SIGNALS.search(q):
        base = int(base * 2.5)      # code blocks are token-dense
    elif _LIST_SIGNALS.search(q):
        base = int(base * 1.8)      # lists need more tokens

    # Category adjustments
    if category == "creative":
        base = int(base * 1.4)      # creative needs more room
    elif category in ("coding", "engineering"):
        base = int(base * 1.6)      # technical answers with examples

    # Clamp
    result = max(OUTPUT_BUDGET_MIN, min(base, ceiling, hard_cap))
    return result


def estimate_from_plan(plan_text: str, level: str) -> int:
    """
    Estimate output budget from the execution plan step count.
    More steps → more synthesis needed in the final answer.
    """
    step_count = len(re.findall(r"^\s*\d+[\.\)]", plan_text, re.MULTILINE))
    # Each step contributes ~60-100 tokens to the final answer
    base = max(OUTPUT_BUDGET_MIN, step_count * 80)
    ceiling = OUTPUT_BUDGET_MAX.get(level, 800)
    return min(base, ceiling)
