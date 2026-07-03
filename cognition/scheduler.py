"""
cognition/scheduler.py — Adaptive module scheduler (v0.9)

The scheduler maps category → pipeline depth and applies two gates:

  1. Reasoning gate (_needs_reasoning): prevents the reasoner from firing on
     simple factual lookups within science/engineering categories.
     e.g. "what is TCP?" is engineering category but needs no reasoning.

  2. Sparse activation override: applied by main.py after schedule() returns,
     disables modules that history shows don't help for a given category.

Profile design principle:
  - Depth is a CEILING, not a guarantee. Adaptive depth and early-exit
    mean "deep" doesn't always mean 5 LLM calls.
  - memory=True means session+vector context is prefetched. For general
    questions this is False by default, BUT the meta-conversation path
    (see router._META_GENERAL) needs session context — handled by
    the session-always path in prefetch.py (session.build() always runs).

Reasoning gate design:
  - _REASON_YES: explicit multi-step signals. Must be specific — broad
    terms like "explain", "implement", "architect" alone must NOT fire
    here because they appear in simple lookup questions too.
  - _REASON_NO: explicit simple-lookup signals. Anchored to question
    start for highest-confidence cases.
  - Default (no match): use word count as tiebreaker.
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

# ── Reasoning YES: specific multi-step signals ────────────────────────────────
# Each pattern here must unambiguously indicate that the question requires
# decomposition. Single words like "implement", "design", "architect" are
# NOT here — they appear in simple questions ("implement means?") and are
# already handled by the category routing.
_REASON_YES = re.compile(
    r"\b(why (does|do|is|are|did|would|should)\b|"
    r"how does .{3,60} work\b|"
    r"how do .{3,60} work\b|"
    r"explain why\b|"
    r"what causes .{3,}|"
    r"what happens when .{3,}|"
    r"(difference|differences) between .{3,}|"
    r"compare .{3,} (to|with|vs|and) .{3,}|"
    r"contrast .{3,}|"
    r"pros and cons\b|"
    r"trade.?offs?\b|"
    r"when (to use|should (i|you|we) use|would you use)\b|"
    r"design (a|an|the) .{3,}|"
    r"step.by.step\b|"
    r"walk me through\b|"
    r"break (it|this|that) down\b|"
    r"analyze .{3,}|analyse .{3,}|"
    r"optimize .{3,}|"
    r"improve (the |its |my |our )?(performance|speed|efficiency|quality)\b)\b",
    re.IGNORECASE,
)

# ── Reasoning NO: simple factual lookups ──────────────────────────────────────
# Anchored at start (^) for highest-confidence matching.
# Also covers mid-sentence patterns like "can you tell me what X is".
_REASON_NO = re.compile(
    r"^(what (is|are|was|were|does|did)\b|"
    r"who (is|was|invented|created|made|discovered|founded|built)\b|"
    r"when (was|did|is|were)\b|"
    r"where (is|was|are|were)\b|"
    r"define\b|"
    r"what does .{1,25} (stand for|mean)\b|"
    r"what.?s (the |a |an )?(meaning|definition|capital|population|name|difference between)\b|"
    r"how (many|much|long|old|tall|fast|far|big|small|large)\b|"
    r"is .{1,50} (true|false|correct|wrong|a|an|the)\b|"
    r"(tell|show|give|explain) me (what|who|where|when|how many|how much)\b|"
    r"(list|name) (the |all |some )?(top|main|common|best|worst)?\b)",
    re.IGNORECASE,
)


def _needs_reasoning(question: str) -> bool:
    """
    Returns True if this question warrants the reasoner being fired.
    False = skip the reasoner → save 1 LLM call.

    Logic:
      YES signal → True  (checked first — overrides everything)
      NO signal  → False
      ≤8 words   → False (short questions are lookups)
      default    → True  (give benefit of the doubt within a deep category)
    """
    q = question.strip()

    if _REASON_YES.search(q):
        return True

    if _REASON_NO.match(q):
        return False

    if len(q.split()) <= 8:
        return False

    return True


def schedule(task: str) -> dict:
    category = classify(task)
    profile  = dict(_PROFILES.get(category, _PROFILES["general"]))

    # Apply reasoning gate
    if profile.get("reasoning") and not _needs_reasoning(task):
        profile["reasoning"] = False

    profile["category"] = category
    return profile
