"""
cognition/symbolic.py — Hybrid Symbolic + Neural Reasoning (v0.1)

Tier 3 Research Item #11 / Research Problem P9 (Monolithic Models).

The problem:
  The current fast_path uses eval() with a whitelist — functional but limited:
  - No unit handling ("convert 5km to miles")
  - No variable solving ("if x + 3 = 7, what is x?")
  - No constraint checking ("can I fit 3 items of size 4 in a bag of size 10?")
  - No date/time arithmetic ("how many days between Jan 5 and March 12?")
  - No boolean/logic evaluation ("if A and not B, is C true?")

  These are deterministic problems that have exact answers.
  Sending them to an LLM is wasteful and introduces hallucination risk.

This module adds a proper symbolic solver layer that handles these cases
with zero LLM calls, using only Python stdlib + ast module.

Layers (tried in order):
  1. Safe AST expression evaluator (replaces eval() fast_path)
  2. Linear equation solver  ("solve x + 3 = 7" → "x = 4")
  3. Unit conversion          ("5km to miles" → "3.107 miles")
  4. Date arithmetic          ("days between Jan 5 2024 and Mar 12 2024")
  5. Constraint check         ("can 3×4 fit in 10?" → "yes, uses 12/10 — no")
  6. Boolean expression       ("true AND false OR true" → "True")

Integration:
  Called from fast_path.try_fast_answer() BEFORE the arithmetic eval.
  Returns (answer: str, solver_used: str) or (None, None) if unsolvable.
"""

import ast
import math
import re
import operator
from datetime import datetime, timedelta
from typing import Optional


# ── 1. Safe AST evaluator (replaces eval-based fast_path) ────────────────────

_SAFE_OPS = {
    ast.Add:  operator.add,
    ast.Sub:  operator.sub,
    ast.Mult: operator.mul,
    ast.Div:  operator.truediv,
    ast.Pow:  operator.pow,
    ast.Mod:  operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    name: getattr(math, name)
    for name in dir(math)
    if not name.startswith("_") and callable(getattr(math, name))
}
_SAFE_FUNCS.update({"abs": abs, "round": round, "int": int, "float": float})

_SAFE_CONSTANTS = {"pi": math.pi, "e": math.e, "inf": math.inf, "tau": math.tau}


class _UnsafeNode(Exception):
    pass


def _eval_node(node: ast.AST) -> float:
    """Recursively evaluate an AST node using only safe operations."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise _UnsafeNode(f"non-numeric constant: {node.value}")

    if isinstance(node, ast.Name):
        name = node.id.lower()
        if name in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[name]
        raise _UnsafeNode(f"unknown name: {node.id}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _SAFE_OPS.get(type(node.op))
        if not op_fn:
            raise _UnsafeNode(f"unsafe unary op: {type(node.op)}")
        return op_fn(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _SAFE_OPS.get(type(node.op))
        if not op_fn:
            raise _UnsafeNode(f"unsafe binary op: {type(node.op)}")
        left  = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("division by zero")
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise _UnsafeNode("complex call")
        fn = _SAFE_FUNCS.get(node.func.id.lower())
        if not fn:
            raise _UnsafeNode(f"unknown function: {node.func.id}")
        args = [_eval_node(a) for a in node.args]
        return fn(*args)

    raise _UnsafeNode(f"unsupported node: {type(node).__name__}")


def safe_eval(expr: str) -> Optional[float]:
    """
    Safely evaluate a mathematical expression.
    Returns float result or None if not parseable/safe.
    """
    expr = expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_node(tree.body)
        if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
            return None
        return result
    except (SyntaxError, _UnsafeNode, ZeroDivisionError, ValueError, TypeError):
        return None


def try_arithmetic(question: str) -> Optional[str]:
    """
    Extract and evaluate arithmetic from a question string.
    Safer than eval() — uses AST-based evaluation.
    """
    if "=" in question and not re.search(r"==|!=|<=|>=", question):
        return None  # equation to solve, not evaluate

    # Extract expression
    clean = re.sub(
        r"(?i)^(what\s+is|calculate|compute|evaluate|solve|find|how\s+much\s+is)\s*",
        "", question.strip()
    ).rstrip("?")

    result = safe_eval(clean)
    if result is None:
        return None

    # Format result
    if isinstance(result, float) and result == int(result):
        return str(int(result))
    if isinstance(result, float):
        return f"{result:.6g}"
    return str(result)


# ── 2. Linear equation solver ─────────────────────────────────────────────────

_EQ_PATTERN = re.compile(
    r"(?:solve|find|what\s+is)\s+([a-zA-Z])\s*(?:if|where|when|:)?\s*"
    r"([\d\s\+\-\*\/\(\)\.a-zA-Z=]+)",
    re.IGNORECASE,
)

_SIMPLE_EQ = re.compile(
    r"^([a-zA-Z])\s*([+\-])\s*([\d.]+)\s*=\s*([\d.]+)$"
    r"|^([\d.]+)\s*([+\-])\s*([a-zA-Z])\s*=\s*([\d.]+)$",
)


def try_linear_equation(question: str) -> Optional[str]:
    """
    Solve simple single-variable linear equations.
    Handles: x + 3 = 7, 2x = 10, x - 5 = 3, 4 + x = 9
    """
    q = question.strip().lower()

    # Pattern: "x + 3 = 7" style
    # Find equations with one variable
    eq_match = re.search(
        r"\b([a-z])\s*([\+\-\*\/]?)\s*([\d.]+)?\s*=\s*([\d.]+)\b"
        r"|\b([\d.]+)\s*([\+\-\*\/])\s*([a-z])\s*=\s*([\d.]+)\b"
        r"|\b([a-z])\s*=\s*([\d.]+)\b",
        q,
    )
    if not eq_match:
        return None

    # Simple x [op] c = result
    m = re.search(
        r"\b([a-z])\s*\+\s*([\d.]+)\s*=\s*([\d.]+)\b", q
    )
    if m:
        var, c, rhs = m.groups()
        x = float(rhs) - float(c)
        return f"{var} = {_fmt(x)}"

    m = re.search(r"\b([a-z])\s*-\s*([\d.]+)\s*=\s*([\d.]+)\b", q)
    if m:
        var, c, rhs = m.groups()
        x = float(rhs) + float(c)
        return f"{var} = {_fmt(x)}"

    m = re.search(r"\b([a-z])\s*\*\s*([\d.]+)\s*=\s*([\d.]+)\b", q)
    if m:
        var, c, rhs = m.groups()
        if float(c) == 0:
            return "no solution (division by zero)"
        x = float(rhs) / float(c)
        return f"{var} = {_fmt(x)}"

    m = re.search(r"\b([\d.]+)\s*\*\s*([a-z])\s*=\s*([\d.]+)\b", q)
    if m:
        c, var, rhs = m.groups()
        if float(c) == 0:
            return "no solution (division by zero)"
        x = float(rhs) / float(c)
        return f"{var} = {_fmt(x)}"

    m = re.search(r"\b([a-z])\s*\/\s*([\d.]+)\s*=\s*([\d.]+)\b", q)
    if m:
        var, c, rhs = m.groups()
        x = float(rhs) * float(c)
        return f"{var} = {_fmt(x)}"

    m = re.search(r"\b([\d.]+)\s*\+\s*([a-z])\s*=\s*([\d.]+)\b", q)
    if m:
        c, var, rhs = m.groups()
        x = float(rhs) - float(c)
        return f"{var} = {_fmt(x)}"

    return None


# ── 3. Unit conversion ────────────────────────────────────────────────────────

# (value, from_unit, to_unit) — returns converted string
_UNIT_TABLE: dict[tuple[str, str], float] = {
    # length
    ("km", "miles"):  0.621371,
    ("miles", "km"):  1.60934,
    ("m", "ft"):      3.28084,
    ("ft", "m"):      0.3048,
    ("m", "cm"):      100.0,
    ("cm", "m"):      0.01,
    ("inches", "cm"): 2.54,
    ("cm", "inches"): 0.393701,
    ("km", "m"):      1000.0,
    ("m", "km"):      0.001,
    # mass
    ("kg", "lbs"):    2.20462,
    ("lbs", "kg"):    0.453592,
    ("g", "oz"):      0.035274,
    ("oz", "g"):      28.3495,
    ("kg", "g"):      1000.0,
    ("g", "kg"):      0.001,
    # temperature handled separately
    # speed
    ("kmh", "mph"):   0.621371,
    ("mph", "kmh"):   1.60934,
    ("ms", "kmh"):    3.6,
    ("kmh", "ms"):    0.27778,
    # data
    ("kb", "mb"):     0.001,
    ("mb", "gb"):     0.001,
    ("gb", "tb"):     0.001,
    ("mb", "kb"):     1000.0,
    ("gb", "mb"):     1000.0,
    ("tb", "gb"):     1000.0,
    ("bytes", "kb"):  0.001,
    ("kb", "bytes"):  1000.0,
    # time
    ("hours", "minutes"): 60.0,
    ("minutes", "seconds"): 60.0,
    ("hours", "seconds"):   3600.0,
    ("days", "hours"):      24.0,
    ("weeks", "days"):      7.0,
}

_UNIT_ALIASES: dict[str, str] = {
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "mile": "miles", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "foot": "ft", "feet": "ft", "centimeter": "cm", "centimeters": "cm",
    "inch": "inches", "kilogram": "kg", "kilograms": "kg", "pound": "lbs",
    "pounds": "lbs", "gram": "g", "grams": "g", "ounce": "oz", "ounces": "oz",
    "kilometer per hour": "kmh", "km/h": "kmh", "kph": "kmh",
    "miles per hour": "mph", "m/s": "ms", "meters per second": "ms",
    "kilobyte": "kb", "kilobytes": "kb", "megabyte": "mb", "megabytes": "mb",
    "gigabyte": "gb", "gigabytes": "gb", "terabyte": "tb", "terabytes": "tb",
    "hour": "hours", "minute": "minutes", "second": "seconds",
    "day": "days", "week": "weeks",
    "celsius": "c", "centigrade": "c", "fahrenheit": "f", "kelvin": "k",
}

_CONVERT_PATTERN = re.compile(
    r"([\d.]+)\s*([\w/ ]+?)\s+(?:to|in|into|as)\s+([\w/ ]+)",
    re.IGNORECASE,
)


def _normalise_unit(unit: str) -> str:
    u = unit.strip().lower()
    return _UNIT_ALIASES.get(u, u)


def try_unit_conversion(question: str) -> Optional[str]:
    """Convert between common units."""
    m = _CONVERT_PATTERN.search(question)
    if not m:
        return None

    value_str, from_raw, to_raw = m.groups()
    try:
        value = float(value_str)
    except ValueError:
        return None

    from_unit = _normalise_unit(from_raw)
    to_unit   = _normalise_unit(to_raw)

    # Temperature (special-cased)
    if from_unit == "c" and to_unit == "f":
        return f"{_fmt(value * 9/5 + 32)} °F"
    if from_unit == "f" and to_unit == "c":
        return f"{_fmt((value - 32) * 5/9)} °C"
    if from_unit == "c" and to_unit == "k":
        return f"{_fmt(value + 273.15)} K"
    if from_unit == "k" and to_unit == "c":
        return f"{_fmt(value - 273.15)} °C"
    if from_unit == "f" and to_unit == "k":
        return f"{_fmt((value - 32) * 5/9 + 273.15)} K"

    factor = _UNIT_TABLE.get((from_unit, to_unit))
    if factor is None:
        return None

    result = value * factor
    return f"{_fmt(result)} {to_raw.strip()}"


# ── 4. Date arithmetic ────────────────────────────────────────────────────────

_DATE_DIFF_PATTERN = re.compile(
    r"(?:how\s+many\s+days|days?\s+between|days?\s+from)\s+"
    r"(.+?)\s+(?:and|to)\s+(.+)",
    re.IGNORECASE,
)

_DATE_FORMATS = [
    "%B %d %Y", "%b %d %Y", "%B %d, %Y", "%b %d, %Y",
    "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
    "%B %d", "%b %d",   # no year — assume current year
]


def _parse_date(text: str) -> Optional[datetime]:
    text = text.strip().rstrip("?")
    for fmt in _DATE_FORMATS:
        try:
            d = datetime.strptime(text, fmt)
            if d.year == 1900:  # no year supplied
                d = d.replace(year=datetime.now().year)
            return d
        except ValueError:
            continue
    return None


def try_date_arithmetic(question: str) -> Optional[str]:
    """Calculate days between two dates."""
    m = _DATE_DIFF_PATTERN.search(question)
    if not m:
        return None
    d1 = _parse_date(m.group(1))
    d2 = _parse_date(m.group(2))
    if d1 is None or d2 is None:
        return None
    delta = abs((d2 - d1).days)
    return f"{delta} days"


# ── 5. Constraint checker ─────────────────────────────────────────────────────

_FIT_PATTERN = re.compile(
    r"(?:can|do|will|does)\s+"
    r"([\d.]+)\s+(?:items?\s+of\s+size|x\s*|×\s*)"
    r"\s*([\d.]+)\s+"
    r"fit\s+in(?:to)?\s+(?:a\s+)?(?:bag|box|container|space)?\s+"
    r"(?:of\s+size\s+)?([\d.]+)",
    re.IGNORECASE,
)

_PACK_PATTERN = re.compile(
    r"([\d.]+)\s*[×x\*]\s*([\d.]+)\s+(?:fit|in|into|<=?)\s+([\d.]+)",
    re.IGNORECASE,
)


def try_constraint_check(question: str) -> Optional[str]:
    """Check simple packing/capacity constraints."""
    for pattern in (_FIT_PATTERN, _PACK_PATTERN):
        m = pattern.search(question)
        if m:
            try:
                count, size, capacity = float(m.group(1)), float(m.group(2)), float(m.group(3))
                total = count * size
                fits = total <= capacity
                used_pct = round(total / capacity * 100, 1) if capacity else 0
                verdict = "Yes" if fits else "No"
                return f"{verdict} — {count}×{size} = {_fmt(total)}, capacity = {_fmt(capacity)} ({used_pct}% used)"
            except (ValueError, ZeroDivisionError):
                return None
    return None


# ── 6. Boolean expression ─────────────────────────────────────────────────────

_BOOL_PATTERN = re.compile(
    r"^(?:what\s+is\s+|evaluate\s+|is\s+it\s+true\s+that\s+)?"
    r"((?:true|false|not\s+(?:true|false)|(?:true|false)\s+(?:and|or|xor)\s+(?:true|false|not\s+\w+))+)\??$",
    re.IGNORECASE,
)


def try_boolean(question: str) -> Optional[str]:
    """Evaluate simple boolean expressions."""
    q = question.strip().lower().rstrip("?")
    q = re.sub(r"^(what is|evaluate|is it true that)\s+", "", q)

    # Replace words with Python equivalents
    q = q.replace(" and ", " and ").replace(" or ", " or ").replace("not ", "not ")
    q = re.sub(r"\btrue\b", "True", q)
    q = re.sub(r"\bfalse\b", "False", q)
    q = re.sub(r"\bxor\b", "^", q)

    # Safety: only booleans and logical ops
    if not re.fullmatch(r"[\s()\w\^andornotTrueFalse]+", q):
        return None

    try:
        tree = ast.parse(q, mode="eval")
        # Only allow BoolOp, UnaryOp(Not), Name(True/False), Constant
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Expression, ast.BoolOp, ast.UnaryOp,
                                     ast.And, ast.Or, ast.Not,
                                     ast.Name, ast.Constant, ast.BitXor)):
                return None
        result = eval(compile(tree, "<bool>", "eval"), {"__builtins__": {}},  # noqa: S307
                      {"True": True, "False": False})
        return str(result)
    except Exception:
        return None


# ── Main entry ────────────────────────────────────────────────────────────────

def try_symbolic(question: str) -> Optional[tuple[str, str]]:
    """
    Try all symbolic solvers in order.
    Returns (answer, solver_name) or None if no solver applies.

    Called from fast_path.try_fast_answer() before the LLM path.
    """
    solvers = [
        (try_arithmetic,         "arithmetic"),
        (try_linear_equation,    "linear_eq"),
        (try_unit_conversion,    "unit_convert"),
        (try_date_arithmetic,    "date_arith"),
        (try_constraint_check,   "constraint"),
        (try_boolean,            "boolean"),
    ]
    for solver_fn, name in solvers:
        try:
            result = solver_fn(question)
            if result is not None:
                return result, name
        except Exception:
            continue
    return None


# ── Utility ───────────────────────────────────────────────────────────────────

def _fmt(n: float) -> str:
    """Format a float: integer if whole, else up to 6 sig figs."""
    if n == int(n) and abs(n) < 1e12:
        return str(int(n))
    return f"{n:.6g}"
