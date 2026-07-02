"""
tools/tool_router.py — Tool use engine with keyword pre-filter.

Upgraded: added a keyword pre-filter that detects obvious tool needs
(math expressions, time requests, code execution) without an LLM call.
Only ambiguous cases fall through to the LLM tool-decision call.

Available tools:
  • calculator  — eval a math expression safely
  • python      — run a Python snippet (sandboxed subprocess)
  • memory      — query the vector memory directly
  • knowledge   — query the knowledge graph
  • time        — return current datetime
  • search      — search recent memories for a term

Tool call format (produced by the LLM):
  TOOL: <name> | <input>
"""

import re
import math
import datetime
from core.brain import think_silent

_vector_memory = None
_knowledge_graph = None


def _set_memory_refs(vm, kg) -> None:
    global _vector_memory, _knowledge_graph
    _vector_memory = vm
    _knowledge_graph = kg


# ── Individual tools ──────────────────────────────────────────────────────────

def _calculator(expr: str) -> str:
    safe = re.fullmatch(r"[\d\s\+\-\*/\(\)\.\%\^eE,a-z_]+", expr.strip())
    if not safe:
        return "Error: unsafe expression."
    try:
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
    results = _vector_memory.recall(query, k=3)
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

TOOL_DESCRIPTIONS = """Tools (use TOOL: name | input):
- calculator | <math expr>   — safe math eval
- python     | <code>        — run Python
- memory     | <query>       — search memories
- knowledge  | <concept>     — query knowledge graph
- time       | any           — current datetime"""


# ── Keyword pre-filter ────────────────────────────────────────────────────────
# Detect obvious tool needs without an LLM call.

_TOOL_KEYWORDS: list[tuple[str, str, str]] = [
    # (tool_name, pattern, input_extraction_hint)
    ("time",       r"\b(what time|current time|what.s the time|what date|today.s date|current date)\b", ""),
    ("calculator", r"\b(\d+[\s\d\+\-\*/\(\)\.\%\^]*[\+\-\*/\^]\s*[\d\(])", ""),
    ("calculator", r"\b(calculate|compute|what is \d|how much is \d|solve for)", ""),
]


def _keyword_tool_check(task: str) -> list[tuple[str, str]]:
    """
    Fast path: detect tool calls without LLM.
    Returns list of (tool_name, input) pairs.
    """
    q = task.lower()
    calls = []

    for tool, pattern, _ in _TOOL_KEYWORDS:
        if re.search(pattern, q, re.IGNORECASE):
            if tool == "time":
                calls.append(("time", ""))
            elif tool == "calculator":
                # Extract the math expression
                m = re.search(r"[\d\s\+\-\*/\(\)\.\%\^eE]+", task)
                if m:
                    calls.append(("calculator", m.group().strip()))
            break  # one tool per keyword scan

    return calls


# ── Parser ────────────────────────────────────────────────────────────────────

def _parse_tool_calls(text: str) -> list[tuple[str, str]]:
    calls = []
    for line in text.splitlines():
        m = re.match(r"TOOL:\s*(\w+)\s*\|\s*(.+)", line.strip(), re.IGNORECASE)
        if m:
            calls.append((m.group(1).lower(), m.group(2).strip()))
    return calls


def _dispatch(calls: list[tuple[str, str]]) -> str:
    outputs = []
    for name, inp in calls:
        tool_fn = _TOOLS.get(name)
        if tool_fn:
            result = tool_fn(inp)
            outputs.append(f"[{name}] → {result}")
        else:
            outputs.append(f"[{name}] → unknown tool")
    return "\n".join(outputs)


# ── Main entry ────────────────────────────────────────────────────────────────

def run_tools_if_needed(task: str, context: str, plan_mode: str = "fast") -> str:
    """
    Determine and run tools for a task.

    Priority:
    1. fast/creative modes — skip entirely (zero LLM calls)
    2. Keyword pre-filter — detect obvious tool needs without LLM
    3. LLM tool-decision — only for ambiguous medium/deep tasks
    """
    if plan_mode in ("fast", "creative"):
        return ""

    # Fast path: keyword detection
    keyword_calls = _keyword_tool_check(task)
    if keyword_calls:
        return _dispatch(keyword_calls)

    # LLM path: only for genuinely ambiguous cases
    decision = think_silent(
        f"{TOOL_DESCRIPTIONS}\nTask: {task}\nContext: {context[:300]}\n"
        "Need tools? Write TOOL calls or NO_TOOLS:",
        level="internal",
    )

    if not decision.strip() or "NO_TOOLS" in decision.upper():
        return ""

    calls = _parse_tool_calls(decision)
    if not calls:
        return ""

    return _dispatch(calls)
