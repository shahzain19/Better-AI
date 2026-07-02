"""
cognition/draft_refine.py — Draft-then-Refine (v0.1)

Research Problem R9 / #9: One Token at a Time.

The original problem: Transformers generate token→token→token.
True speculative decoding requires a draft model + verification model
running in parallel — not available on a single Qwen2.5 1.5B setup.

Software approximation for single-model setups:
  1. Generate a SHORT silent draft (internal level = ~160 tokens)
     using a compressed version of the prompt.
  2. Score the draft's coverage of the question (same heuristic as
     executor_loop's early-exit, zero LLM).
  3. Decision:
     a. Coverage ≥ HIGH_THRESHOLD (0.75): draft is good enough.
        Stream it directly as the answer. Saved the expensive streaming
        call (no regeneration at complex budget).
     b. Coverage ≥ LOW_THRESHOLD (0.50): draft has useful content.
        Use it as a PREFIX in the real streaming call — the model
        continues from the draft instead of from scratch.
     c. Coverage < LOW_THRESHOLD: draft is poor. Discard silently,
        run full streaming call as normal.

Why this saves compute:
  - Case (a): replaces a 1800-token streaming call with a 160-token
    silent call. ~11x token reduction for well-covered questions.
  - Case (b): the streaming call starts with context already established,
    so it converges faster and generates fewer redundant tokens.
  - Case (c): zero wasted tokens — the draft call was ~160 tokens at
    internal level which is what the critic/reasoner also costs.

When it fires:
  Only for "complex" level (deep/engineering/coding). Simple and medium
  questions are fast enough that the overhead of a draft isn't worthwhile.
  Also skips if a full exec_trace already exists (trace serves as the draft).

Coverage scoring: reuses _coverage_score from executor_loop.py.
"""

import re
from core.brain import think_silent, think_fast

HIGH_THRESHOLD = 0.75   # draft is good enough to stream directly
LOW_THRESHOLD  = 0.50   # draft is useful as a prefix


# ── Coverage scorer (mirrors executor_loop._coverage_score) ──────────────────

_UNRESOLVED = re.compile(
    r"\b(todo|unclear|need to|not sure|unknown|missing|tbd|pending|"
    r"would need|requires further|cannot determine)\b",
    re.IGNORECASE,
)
_CONCRETE = re.compile(
    r"(\d{2,}|```|def |class |return |result:|output:|answer:|therefore|"
    r"conclusion:|in summary|the answer is)",
    re.IGNORECASE,
)

_STOP = frozenset({
    "a","an","the","is","are","was","were","be","to","of","in","for","on",
    "with","and","or","but","not","i","me","my","you","it","this","that",
})


def _coverage_score(goal: str, trace: str) -> float:
    if not trace:
        return 0.0
    goal_words = {
        w.lower() for w in re.findall(r"\b\w{3,}\b", goal)
        if w.lower() not in _STOP
    }
    if not goal_words:
        return 0.5
    trace_lower = trace.lower()
    overlap = sum(1 for w in goal_words if w in trace_lower)
    keyword_score = overlap / len(goal_words)
    unresolved = len(_UNRESOLVED.findall(trace))
    penalty = min(0.3, unresolved * 0.1)
    concrete = len(_CONCRETE.findall(trace))
    bonus = min(0.2, concrete * 0.05)
    return max(0.0, min(1.0, keyword_score - penalty + bonus))


# ── Draft generation ──────────────────────────────────────────────────────────

def _build_draft_prompt(question: str, context: str) -> str:
    """Compact prompt for the silent draft call."""
    ctx_snippet = context[:400] if context else ""
    return (
        f"Answer this concisely (key points only, no padding):\n"
        f"Q: {question}\n"
        f"{'Context: ' + ctx_snippet if ctx_snippet else ''}\n"
        f"Answer:"
    )


# ── Main entry ────────────────────────────────────────────────────────────────

def draft_then_refine(
    question: str,
    context: str,
    full_prompt: str,
    level: str,
    exec_trace: str = "",
) -> tuple[str, str]:
    """
    Attempt draft-then-refine for complex-level questions.

    Args:
        question:    original user question
        context:     assembled context block
        full_prompt: the full final answer prompt (used for case b/c)
        level:       budget level — only "complex" triggers drafting
        exec_trace:  if non-empty, skip drafting (trace already acts as draft)

    Returns:
        (answer, mode) where mode is one of:
          "draft_direct"  — draft was good enough, streamed directly
          "draft_prefix"  — draft used as prefix in refinement prompt
          "full"          — draft discarded or skipped, full call used
    """
    # Only draft for complex questions with no existing trace
    if level != "complex" or exec_trace:
        answer = think_fast(full_prompt, level=level)
        return answer, "full"

    # ── Generate silent draft ──────────────────────────────────────────────────
    draft_prompt = _build_draft_prompt(question, context)
    draft = think_silent(draft_prompt, level="internal")

    coverage = _coverage_score(question, draft)

    # ── Case (a): draft is sufficient — stream it directly ────────────────────
    if coverage >= HIGH_THRESHOLD:
        # Stream the draft so the user still sees token-by-token output
        stream_prompt = (
            f"You are AeroMind. Present this answer clearly and directly.\n"
            f"Do not add extra content — only format and present:\n\n"
            f"{draft}\n\n"
            f"QUESTION: {question}\nFINAL ANSWER:"
        )
        answer = think_fast(stream_prompt, level="simple")   # short budget — just formatting
        return answer, "draft_direct"

    # ── Case (b): draft is partially useful — use as prefix ───────────────────
    if coverage >= LOW_THRESHOLD:
        prefix_prompt = (
            f"{full_prompt}\n\n"
            f"[DRAFT — continue and improve from here]:\n{draft[:400]}\n\n"
            f"IMPROVED ANSWER:"
        )
        answer = think_fast(prefix_prompt, level=level)
        return answer, "draft_prefix"

    # ── Case (c): draft is poor — full call ───────────────────────────────────
    answer = think_fast(full_prompt, level=level)
    return answer, "full"


def should_draft(level: str, exec_trace: str) -> bool:
    """Quick gate — returns True if draft-then-refine is worth attempting."""
    return level == "complex" and not exec_trace
