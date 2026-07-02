"""
cognition/scheduler.py — Adaptive module scheduler (v0.7)

R10 / R11 upgrade: Reasoning Overkill gate

The original scheduler blindly activates reasoning for *all* science/
medium tasks. But "what is photosynthesis?" doesn't need a sub-problem
decomposition — it needs a concise factual answer.

Added: _needs_reasoning() heuristic that checks whether the question
actually requires multi-step analysis before firing the reasoner.
Signals that suggest reasoning IS needed:
  - multi-part question ("and", "also", "compare", "difference between")
  - causal or mechanism questions ("why", "how does X cause Y")
  - tradeoff questions ("pros and cons", "when to use", "vs")
  - design/architecture questions
Signals that suggest reasoning is NOT needed:
  - simple definition ("what is X", "define X")
  - single factual lookup ("who invented", "when was", "what year")
  - yes/no questions
"""

import re
from cognition.router import classify


_PROFILES = {
    "engineering": {"mode": "deep",   "memory": True,  "reasoning": True,  "critic": True},
    "coding":      {"mode": "deep",   "memory": True,  "reasoning": True,  "critic": True},
    "science":     {"mode": "medium", "memory": True,  "reasoning": True,  "critic": False},
    "creative":    {"mode": "medium", "memory": False, "reasoning": False, "critic": False},
    "general":     {"mode": "fast",   "memory": False, "reasoning": False, "critic": False},
}

# Patterns that indicate multi-step reasoning IS needed
_REASON_YES = re.compile(
    r"\b(why|how does|how do|explain why|what causes|what happens when|"
    r"difference between|compare|contrast|pros and cons|trade.?off|"
    r"when (to|should|would)|design|architect|implement|optimize|"
    r"step by step|walk me through|break down|analyze|analyse)\b",
    re.IGNORECASE,
)

# Patterns that indicate simple factual lookup — no reasoning needed
_REASON_NO = re.compile(
    r"^(what is|what are|who is|who was|when (was|did|is)|where is|"
    r"define|what does .{1,20} stand for|what.s the (capital|meaning|definition)|"
    r"how (many|much|long|old|tall|fast)|is .{1,40} (true|false|correct|a|an|the))\b",
    re.IGNORECASE,
)


def _needs_reasoning(question: str) -> bool:
    """
    Heuristic gate: should the reasoner fire for this question?
    Returns False for simple factual lookups → saves 1 LLM call.
    """
    q = question.strip()

    # Explicit yes-reasoning signal takes priority — check FIRST
    # These override even short questions
    if _REASON_YES.search(q):
        return True

    # Explicit no-reasoning signal — simple factual lookup
    if _REASON_NO.match(q):
        return False

    # Word count heuristic: short questions are usually lookups
    if len(q.split()) <= 6:
        return False

    # Default: reason if the category profile says to
    return True


def schedule(task: str) -> dict:
    category = classify(task)
    profile  = dict(_PROFILES.get(category, _PROFILES["general"]))

    # Apply reasoning gate — prevents overkill on simple medium/science queries
    if profile.get("reasoning") and not _needs_reasoning(task):
        profile["reasoning"] = False

    profile["category"] = category
    return profile
