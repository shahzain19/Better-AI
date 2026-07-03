#!/usr/bin/env python3
"""Quality check — no misclassifications, routing matches human intent."""

import sys
sys.path.insert(0, '/home/shyn/Desktop/AeroMind')

# Minimal stubs to avoid dep errors
import types
for mod in ['ollama', 'chromadb', 'sentence_transformers', 'networkx', 'numpy']:
    sys.modules.setdefault(mod, types.ModuleType(mod))

from cognition.router import classify
from cognition.scheduler import schedule

# Test suite: (question, expected_category, expected_mode, expected_reasoning)
TESTS = [
    # ── Meta/conversation → general/fast, no reasoning needed ─────────────────
    ("what were we talking about in the previous chats", "general", "fast", False),
    ("summarize our conversation", "general", "fast", False),
    ("what did we discuss earlier", "general", "fast", False),
    ("remind me what I asked before", "general", "fast", False),
    
    # ── Simple factual lookups → correct category, NO reasoning ───────────────
    ("what is TCP", "engineering", "deep", False),
    ("what is photosynthesis", "science", "medium", False),
    ("who invented Python", "general", "fast", False),
    ("what is 2+2", "general", "fast", False),
    ("define recursion", "coding", "deep", False),
    ("what does SQL stand for", "coding", "deep", False),
    ("tell me about machine learning", "science", "medium", False),
    
    # ── Complex questions → correct category WITH reasoning ───────────────────
    ("explain why TCP uses a 3-way handshake", "engineering", "deep", True),
    ("how does photosynthesis work", "science", "medium", True),
    ("what are the pros and cons of microservices", "engineering", "deep", True),
    ("compare quicksort vs mergesort", "coding", "deep", True),
    ("design a rate limiter", "engineering", "deep", True),
    ("why does gravity pull objects down", "science", "medium", True),
    
    # ── Coding questions → coding, not engineering/science ────────────────────
    ("write a Python function to sort a list", "coding", "deep", True),
    ("how do I fix this bug in my code", "coding", "deep", True),
    ("implement a binary search in JavaScript", "coding", "deep", True),
    ("debug this function", "coding", "deep", False),
    
    # ── Creative → creative, not science/engineering ──────────────────────────
    ("write a poem about the ocean", "creative", "medium", False),
    ("create a short story about a robot", "creative", "medium", False),
    ("brainstorm names for a fantasy character", "creative", "medium", False),
    
    # ── General questions → general, not over-engineered ──────────────────────
    ("what should I do today", "general", "fast", False),
    ("can you help me", "general", "fast", False),
    ("is it going to rain", "general", "fast", False),
    ("what's the best way to learn", "general", "fast", False),
    
    # ── Edge cases that USED TO fail ──────────────────────────────────────────
    ("how does billing work", "general", "fast", False),  # not science
    ("how does this function work", "coding", "deep", True),  # not science
    ("who invented python", "general", "fast", False),  # not coding (no programming context)
    ("python code for sorting", "coding", "deep", True),  # YES coding (explicit context)
]

print("Classification Quality Check")
print("=" * 100)

failures = []
for question, expect_cat, expect_mode, expect_reason in TESTS:
    plan = schedule(question)
    cat = plan["category"]
    mode = plan["mode"]
    reason = plan["reasoning"]
    
    cat_ok = (cat == expect_cat)
    mode_ok = (mode == expect_mode)
    reason_ok = (reason == expect_reason)
    all_ok = cat_ok and mode_ok and reason_ok
    
    status = "✓" if all_ok else "✗"
    
    if not all_ok:
        failures.append({
            "question": question,
            "expected": f"{expect_cat}/{expect_mode}/reason={expect_reason}",
            "got": f"{cat}/{mode}/reason={reason}",
        })
    
    print(f"{status} {cat:12s} {mode:6s} reason={str(reason):5s}  |  {question[:60]}")

print("=" * 100)

if failures:
    print(f"\n{len(failures)} FAILURES:\n")
    for f in failures:
        print(f"  ✗ {f['question']}")
        print(f"    Expected: {f['expected']}")
        print(f"    Got:      {f['got']}")
        print()
    sys.exit(1)
else:
    print(f"✓ All {len(TESTS)} tests passed — no misclassifications, quality preserved.")
    sys.exit(0)
