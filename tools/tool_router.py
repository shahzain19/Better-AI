"""
tools/tool_router.py — Tool use engine.

AeroMind can call a small set of grounded tools instead of hallucinating.
The planner decides WHICH tools to call; this module handles dispatch and
injects results back into context before the final answer.

Available tools:
  • calculator  — eval a math expression safely
  • python      — run a Python snippet (sandboxed subprocess)
  • memory      — query the vector memory directly
  • knowledge   — query the knowledge graph
  • time        — return current datetime

Tool call format (produced by the LLM):
  TOOL: <name> | <input>

The router parses that format, executes the tool, and returns results.
"""

import re
import math
import datetime
from core.brain import think_silent

# Lazy imports to avoid circular deps — injected at call time
_vector_memory = None
_knowledge_graph = None


def _set_memory_refs(vm, kg) -> None:
    """Called by main.py to inject singletons."""
    global _vector_memory, _knowledge_graph
    _vector_memory = vm
    _knowledge_graph = kg


# ── Individual tools ──────────────────────────────────────────────────────────

def _calculator(expr: str) -> str:
    """Safely evaluate a math expression."""
    # Whitelist: digits, operators, parens, dots, spaces, math functions
    safe = re.fullmatch(r"[\d\s\+\-\*/\(\)\.\%\^eE,a-z_]+", expr.strip())
    if not safe:
        return "Error: unsafe expression."
    try:
        # Expose only math module functions
        allowed = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        allowed["abs"] = abs
        result = eval(expr, {"__builtins__": {}}, allowed)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def _python(code: str) -> str:
    from tools.executor import run_python
    result = run_python(code)
    if result["ok"]:
        return result["stdout"] or "(no output)"
    return f"Error: {result['stderr']}"


def _memory_query(query: str) -> str:
    if _vector_memory is None:
        return "(memory not available)"
    results = _vector_memory.recall(query, k=2)
    return "\n---\n".join(results) if results else "(no memories found)"


def _knowledge_query(concept: str) -> str:
    if _knowledge_graph is None:
        return "(knowledge graph not available)"
    result = _knowledge_graph.query(concept)
    return result if result else f"(no knowledge about '{concept}')"


def _get_time(_: str) -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


_TOOLS = {
    "calculator": _calculator,
    "python":     _python,
    "memory":     _memory_query,
    "knowledge":  _knowledge_query,
    "time":       _get_time,
}

TOOL_DESCRIPTIONS = """Available tools:
- calculator | <math expression>     — evaluate math safely
- python     | <python code>         — run Python snippet
- memory     | <query>               — search past memories
- knowledge  | <concept>             — query knowledge graph
- time       | (any)                 — get current datetime

To use a tool, write exactly:
TOOL: <name> | <input>"""


# ── Router ────────────────────────────────────────────────────────────────────

def _parse_tool_calls(text: str) -> list[tuple[str, str]]:
    """Extract all TOOL: name | input lines from LLM output."""
    calls = []
    for line in text.splitlines():
        m = re.match(r"TOOL:\s*(\w+)\s*\|\s*(.+)", line.strip(), re.IGNORECASE)
        if m:
            calls.append((m.group(1).lower(), m.group(2).strip()))
    return calls


def run_tools_if_needed(task: str, context: str, plan_mode: str = "fast") -> str:
    """
    Ask the LLM whether it needs tools for this task.
    Skipped entirely for fast/simple tasks — saves one LLM call.
    Returns empty string if no tools needed.
    """
    # Fast tasks never need tools — saves one full LLM round-trip
    if plan_mode == "fast":
        return ""

    decision = think_silent(
        f"{TOOL_DESCRIPTIONS}\nTask: {task}\nContext: {context[:400]}\n"
        "Need tools? List TOOL calls or reply NO_TOOLS",
        level="internal",
    )

    if not decision.strip() or "NO_TOOLS" in decision.upper():
        return ""

    calls = _parse_tool_calls(decision)
    if not calls:
        return ""

    outputs = []
    for name, inp in calls:
        tool_fn = _TOOLS.get(name)
        if tool_fn:
            result = tool_fn(inp)
            outputs.append(f"[{name}({inp!r})] → {result}")
        else:
            outputs.append(f"[{name}] → unknown tool")

    return "\n".join(outputs)
