"""
cognition/executor_loop.py — Execution loop with early-exit (v0.6)

Research Problem 7: The system doesn't know when to stop thinking.

Upgrade: after each step, a lightweight confidence heuristic checks
whether the accumulated trace is sufficient to answer the goal.
If it is, the loop exits early — no more steps run.

For a 4-step plan where step 2 already fully resolves the goal, this
saves 2 LLM calls (steps 3 + 4) and reduces the final context size.

Confidence heuristic (zero LLM calls):
  - Keyword overlap between goal and accumulated trace
  - Presence of concrete outputs (numbers, code, decisions)
  - No unresolved markers ("TODO", "?", "unclear", "need to")
"""

import re
from core.brain import think_silent
from tools.tool_router import _parse_tool_calls, _TOOLS, TOOL_DESCRIPTIONS

MAX_STEPS   = 5    # reduced from 6 — 5 is enough for nearly all real tasks
MAX_RETRIES = 1
EARLY_EXIT_THRESHOLD = 0.65   # trace coverage score above which we stop early


# ── Step parser ───────────────────────────────────────────────────────────────

def _parse_steps(plan_text: str) -> list[str]:
    steps = []
    for line in plan_text.splitlines():
        m = re.match(r"^\s*\d+[\.\)]\s*(.+)", line)
        if m:
            steps.append(m.group(1).strip())
    return steps[:MAX_STEPS]


# ── Early-exit heuristic ──────────────────────────────────────────────────────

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


def _coverage_score(goal: str, trace: str) -> float:
    """
    Heuristic: how well does the trace cover the goal?
    Returns 0.0–1.0. No LLM call.
    """
    if not trace:
        return 0.0

    # Keyword overlap: goal keywords present in trace
    stop = {"a","an","the","is","are","was","were","be","to","of","in","for",
            "how","what","why","when","where","who","do","does","can","could",
            "would","should","i","my","me","it","this","that","with","and","or"}
    goal_words = {w.lower() for w in re.findall(r"\b\w{3,}\b", goal)} - stop
    if not goal_words:
        return 0.5
    trace_lower = trace.lower()
    overlap = sum(1 for w in goal_words if w in trace_lower)
    keyword_score = overlap / len(goal_words)

    # Penalty for unresolved markers
    unresolved_count = len(_UNRESOLVED.findall(trace))
    penalty = min(0.3, unresolved_count * 0.1)

    # Bonus for concrete outputs
    concrete_count = len(_CONCRETE.findall(trace))
    bonus = min(0.2, concrete_count * 0.05)

    score = keyword_score - penalty + bonus
    return max(0.0, min(1.0, score))


# ── Step executor ─────────────────────────────────────────────────────────────

def _execute_step(step: str, context_so_far: str, attempt: int = 0) -> dict:
    """
    Execute one plan step.
    Returns {"step", "output", "tool_used", "success"}
    """
    decision = think_silent(
        f"Execute this plan step. Use a tool if needed.\n"
        f"Step: {step}\n"
        f"Context: {context_so_far[:600]}\n"
        "TOOL: name | input  OR write output directly.",
        level="internal",
    )

    tool_calls = _parse_tool_calls(decision)
    if tool_calls:
        name, inp = tool_calls[0]
        fn = _TOOLS.get(name)
        if fn:
            result = fn(inp)
            return {"step": step, "output": result, "tool_used": name, "success": True}
        return {"step": step, "output": f"unknown tool: {name}", "tool_used": name, "success": False}

    return {"step": step, "output": decision.strip(), "tool_used": None, "success": True}


def _should_replan(step_result: dict, remaining: list[str]) -> tuple[bool, list[str]]:
    if step_result["success"]:
        return False, remaining
    decision = think_silent(
        f"Step failed. Re-plan remaining steps?\n"
        f"Failed: {step_result['step']}\nError: {step_result['output']}\n"
        f"Remaining: {remaining}\nYES (numbered) or NO.",
        level="internal",
    )
    if "YES" in decision.upper():
        new_steps = _parse_steps(decision)
        return bool(new_steps), new_steps or remaining
    return False, remaining


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_execution_loop(goal: str, plan_text: str, max_steps_override: int | None = None) -> str:
    """
    Execute a multi-step plan with early-exit.

    Returns a structured trace, or empty string if plan < 2 steps.
    Exits early when the coverage heuristic signals the goal is met.

    max_steps_override: if provided, caps the number of steps run.
    This is set by adaptive_depth.py which learns the minimum needed
    per (category, question_complexity) bucket.
    """
    steps = _parse_steps(plan_text)
    if len(steps) < 2:
        return ""

    # Apply adaptive depth cap
    effective_max = max_steps_override if max_steps_override is not None else MAX_STEPS
    steps = steps[:effective_max]

    trace_lines = [f"Plan: {len(steps)} steps for '{goal[:60]}' (budget={effective_max})\n"]
    context_so_far = (
        f"Goal: {goal}\n\nTools available:\n{TOOL_DESCRIPTIONS}"
    )
    remaining = list(steps)
    steps_run = 0

    while remaining:
        step = remaining.pop(0)
        result = _execute_step(step, context_so_far)

        if not result["success"] and MAX_RETRIES > 0:
            result = _execute_step(step, context_so_far, attempt=1)

        tag    = f"[{result['tool_used']}]" if result["tool_used"] else "[LLM]"
        status = "✓" if result["success"] else "✗"
        line   = f"{status} {step}\n   {tag} {result['output'][:280]}"
        trace_lines.append(line)
        context_so_far += f"\nStep: {step}\nResult: {result['output'][:180]}"
        steps_run += 1

        # Re-plan on failure
        if not result["success"] and remaining:
            replanned, remaining = _should_replan(result, remaining)
            if replanned:
                trace_lines.append("  ↻ Re-planned.")

        # ── Early exit: check if goal is already covered ──────────────────────
        if remaining:
            accumulated_trace = "\n".join(trace_lines)
            coverage = _coverage_score(goal, accumulated_trace)
            if coverage >= EARLY_EXIT_THRESHOLD:
                trace_lines.append(
                    f"  ⚡ Early exit after {steps_run} steps "
                    f"(coverage={coverage:.2f}, {len(remaining)} steps skipped)"
                )
                break

    return "\n".join(trace_lines)
