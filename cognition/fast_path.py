"""
cognition/fast_path.py — Zero-LLM answer paths (v0.9)

Research Problem 9: Monolithic Models
Research Problem 1: Models Are Overqualified
Research Problem #11: Hybrid Symbolic + Neural

Previous version used eval() with a regex whitelist for arithmetic.
This version delegates to the symbolic solver layer which:
  - Uses AST-based evaluation instead of eval() (safer)
  - Handles unit conversions, linear equations, date arithmetic,
    constraint checks, and boolean expressions
  - All with zero LLM calls

Order of attempts:
  1. symbolic.py  — arithmetic, equations, units, dates, constraints, booleans
  2. _try_time()  — datetime.now() for time/date queries
  3. _try_kg()    — definition lookup from knowledge graph

Returns None if no fast path applies → full cognitive pipeline runs.
"""

import re
import datetime

from cognition.symbolic import try_symbolic


# ── Time/date fast path ───────────────────────────────────────────────────────

_TIME_PATTERNS = re.compile(
    r"\b(what (time|date|day)|current (time|date|day)|today.s date|"
    r"what.s the time|what.s today)\b",
    re.IGNORECASE,
)


def _try_time(question: str) -> str | None:
    if _TIME_PATTERNS.search(question):
        now = datetime.datetime.now()
        return now.strftime("%A, %B %d %Y — %H:%M:%S")
    return None


# ── KG fast path ──────────────────────────────────────────────────────────────

_DEFINITION_PATTERNS = re.compile(
    r"^(what is|what are|define|what does .{1,20} mean)\s+(.+)",
    re.IGNORECASE,
)


def _try_kg(question: str, kg) -> str | None:
    """
    If the question is a simple definition lookup and the KG has a node
    for the concept, return the subgraph as the answer directly.
    """
    if kg is None:
        return None
    m = _DEFINITION_PATTERNS.match(question.strip())
    if not m:
        return None
    concept = m.group(2).strip().rstrip("?").lower()
    result = kg.query(concept)
    if result and len(result.splitlines()) >= 2:
        return f"From knowledge graph:\n{result}"
    return None


# ── Main entry ────────────────────────────────────────────────────────────────

def try_fast_answer(question: str, kg=None) -> str | None:
    """
    Attempt to answer without any LLM call.
    Returns the answer string if successful, None if LLM is needed.

    Order:
      1. Symbolic solver (arithmetic, equations, units, dates, constraints)
      2. Time/date
      3. KG definition lookup
    """
    # Symbolic solver — replaces the old eval()-based arithmetic
    sym = try_symbolic(question)
    if sym is not None:
        answer, solver = sym
        return answer

    return (
        _try_time(question)
        or _try_kg(question, kg)
    )
