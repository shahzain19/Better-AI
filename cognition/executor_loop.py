"""
cognition/executor_loop.py — Multi-Step Planner with Execution.

Turns a plan into an actual execution loop:
  Plan → Execute step → Observe result → Re-plan if blocked → Continue.

Each step can:
  - Use a tool (python, calculator, memory, knowledge)
  - Ask the LLM to produce intermediate output
  - Decide to skip, retry, or stop early

The loop produces a structured trace of what was done at each step,
which gets injected into the final answer prompt as grounded evidence.

Only activated when plan["mode"] == "deep" and the task has multiple
identifiable sub-tasks (detected by step count from planner output).
"""

import re
from core.brain import think_silent
from tools.tool_router import _parse_tool_calls, _TOOLS, TOOL_DESCRIPTIONS

MAX_STEPS     = 6
MAX_RETRIES   = 1


def _parse_steps(plan_text: str) -> list[str]:
    """Extract numbered steps from planner output."""
    steps = []
    for line in plan_text.splitlines():
        m = re.match(r"^\s*\d+[\.\)]\s*(.+)", line)
        if m:
            steps.append(m.group(1).strip())
    return steps[:MAX_STEPS]


def _execute_step(step: str, context_so_far: str, attempt: int = 0) -> dict:
    """
    Execute one plan step. Returns:
      {"step": str, "output": str, "tool_used": str|None, "success": bool}
    """
    decision = think_silent(
        f"Execute this plan step. Use a tool if needed.\n"
        f"{TOOL_DESCRIPTIONS}\n"
        f"Step: {step}\n"
        f"Context so far: {context_so_far[:600]}\n"
        "If you need a tool write TOOL: name | input. "
        "Otherwise write the output directly.",
        level="internal",
    )

    tool_calls = _parse_tool_calls(decision)

    if tool_calls:
        name, inp = tool_calls[0]
        tool_fn = _TOOLS.get(name)
        if tool_fn:
            result = tool_fn(inp)
            return {"step": step, "output": result, "tool_used": name, "success": True}
        return {"step": step, "output": f"unknown tool: {name}", "tool_used": name, "success": False}

    # No tool — LLM output is the result
    return {"step": step, "output": decision.strip(), "tool_used": None, "success": True}


def _should_replan(step_result: dict, remaining_steps: list[str]) -> tuple[bool, list[str]]:
    """Ask LLM if we need to adjust remaining steps given an unexpected result."""
    if step_result["success"]:
        return False, remaining_steps

    decision = think_silent(
        f"A plan step failed. Should we re-plan the remaining steps?\n"
        f"Failed step: {step_result['step']}\n"
        f"Error: {step_result['output']}\n"
        f"Remaining steps: {remaining_steps}\n"
        "Reply YES with revised steps (numbered) or NO.",
        level="internal",
    )

    if "YES" in decision.upper():
        new_steps = _parse_steps(decision)
        return bool(new_steps), new_steps or remaining_steps

    return False, remaining_steps


def run_execution_loop(goal: str, plan_text: str) -> str:
    """
    Execute a multi-step plan and return a structured trace.
    Returns empty string if plan has fewer than 2 steps (not worth the overhead).
    """
    steps = _parse_steps(plan_text)

    if len(steps) < 2:
        return ""   # single-step plans don't need a loop

    trace_lines = [f"Executing {len(steps)}-step plan for: {goal}\n"]
    context_so_far = f"Goal: {goal}"
    remaining = list(steps)

    while remaining:
        step = remaining.pop(0)
        result = _execute_step(step, context_so_far)

        # Retry once on failure
        if not result["success"] and MAX_RETRIES > 0:
            result = _execute_step(step, context_so_far, attempt=1)

        tag = f"[{result['tool_used']}]" if result["tool_used"] else "[LLM]"
        status = "✓" if result["success"] else "✗"
        line = f"{status} Step: {step}\n  {tag} {result['output'][:300]}"
        trace_lines.append(line)
        context_so_far += f"\n\nStep: {step}\nResult: {result['output'][:200]}"

        # Re-plan if a step failed and there are steps remaining
        if not result["success"] and remaining:
            replanned, remaining = _should_replan(result, remaining)
            if replanned:
                trace_lines.append("  ↻ Re-planned remaining steps.")

    return "\n".join(trace_lines)
