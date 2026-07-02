"""
cognition/fast_path.py — Zero-LLM answer paths (v0.7)

Research Problem 9: Monolithic Models
Research Problem 1: Models Are Overqualified

Some questions have deterministic or near-deterministic answers that
don't need a language model at all:
  - Pure arithmetic: "what is 144 / 12" → calculator
  - Time/date: "what time is it" → datetime
  - KG-resolvable: previously learned facts that can be returned directly

This module runs BEFORE any LLM call. If it returns a non-None string,
the entire cognition pipeline is skipped — zero model inference.

This is the software-level equivalent of "routing to the right component"
from Problem 9 / the specialized components idea.
"""

import re
import math
import datetime


# ── Arithmetic fast path ──────────────────────────────────────────────────────

# Matches expressions like "what is 144/12", "calculate 3^4 + 2", "2+2", etc.
_ARITH_EXTRACT = re.compile(
    r"(?:what(?:\s+is|'s)?|calculate|compute|evaluate|solve)?\s*"
    r"([\d\s\+\-\*/\(\)\.\%\^eE]+(?:[\+\-\*/\^][\d\s\(\)\.]+)+)",
    re.IGNORECASE,
)
_MATH_FUNCS = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
_MATH_FUNCS["abs"] = abs


def _try_arithmetic(question: str) -> str | None:
    """Return computed result string or None if not arithmetic."""
    # If the question contains '=' it's likely asking to solve an equation,
    # not compute a value — skip to avoid false positives like "2+2=?"
    if "=" in question:
        return None
    m = _ARITH_EXTRACT.search(question.strip())
    if not m:
        return None
    expr = m.group(1).strip()
    # Safety: only digits, operators, parens, dots, spaces
    if not re.fullmatch(r"[\d\s\+\-\*/\(\)\.\%\^eE_]+", expr):
        return None
    try:
        result = eval(expr, {"__builtins__": {}}, _MATH_FUNCS)  # noqa: S307
        # Guard against infinity and division by zero results
        if isinstance(result, float) and (result != result or abs(result) == float("inf")):
            return None
        return str(result)
    except (ZeroDivisionError, ValueError, OverflowError):
        return "Error: cannot compute (division by zero or overflow)"
    except Exception:
        return None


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

    Order: arithmetic → time → KG lookup
    """
    return (
        _try_arithmetic(question)
        or _try_time(question)
        or _try_kg(question, kg)
    )
