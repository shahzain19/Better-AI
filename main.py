"""
AeroMind — Main Cognitive Loop  (v0.4)
=======================================

Tier 1 (v0.3):
  Knowledge Graph · Reflection · Tool Use · Session Memory · Streaming API

Tier 2 (v0.4):
  6.  Sparse Activation   — learns which modules help per category; skips ones
                            that don't, reducing LLM calls over time.
  7.  Memory Sleep Cycle  — background dedup + prune keeps vector DB lean.
  8.  Execution Loop      — deep tasks run plan→execute→observe step-by-step.
  9.  Confidence Retry    — auto-retries low-confidence answers (once, max).
  10. Session Identity    — UUID sessions with confidence/topic tracking.

Optimisations vs v0.3:
  • num_predict hard-capped per call level → model stops at budget, not whenever.
  • num_ctx sized to call level → smaller KV-cache = faster per-token.
  • Whitespace-normalised cache key → same semantic prompt hits cache regardless
    of minor spacing differences.
  • All internal prompts minified → fewer tokens processed per sub-call.
  • Tool check skipped entirely for fast/simple tasks → saves one LLM call.
  • KG.learn() only runs for memory-enabled tasks → saves one LLM call.
  • JSONL log → O(1) append instead of O(n) JSON array rewrite.
"""

import concurrent.futures
import atexit

from core.brain import think_fast, cache_stats
from cognition.scheduler import schedule
from cognition.token_budget import decide
from cognition.planner import create_plan
from cognition.reasoner import reason
from cognition.critic import critique
from cognition.confidence import check
from cognition.context import ContextManager
from cognition.reflection import reflect
from cognition.sparse import SparseActivation
from cognition.executor_loop import run_execution_loop
from cognition.retry import maybe_retry, _parse_confidence

from memory.vector_memory import VectorMemory
from memory.knowledge_graph import KnowledgeGraph
from memory.session import SessionMemory
from memory.consolidation import MemoryConsolidation
from memory.identity import SessionIdentity
from memory.json_memory import save as log_to_json

from tools.tool_router import run_tools_if_needed, _set_memory_refs


# ── Singletons ────────────────────────────────────────────────────────────────
_memory       = VectorMemory()
_kg           = KnowledgeGraph()
_session      = SessionMemory()
_context      = ContextManager()
_sparse       = SparseActivation()
_consolidator = MemoryConsolidation()
_identity     = SessionIdentity()

_set_memory_refs(_memory, _kg)

# Start sleep cycle in background — runs every 5 minutes when idle
_consolidator.start_background()

# Save session identity on exit
atexit.register(lambda: _identity.save())


# ── Helpers ───────────────────────────────────────────────────────────────────

def _header(label: str) -> None:
    print(f"\n{'─'*10} {label} {'─'*10}")


# ── Core loop ─────────────────────────────────────────────────────────────────

def run_aeromind(user_input: str) -> str:

    # ── 1. Schedule ───────────────────────────────────────────────────────────
    _header("Scheduler")
    plan = schedule(user_input)

    # Sparse activation — disable modules that consistently add no value
    plan = _sparse.override(plan)
    print(plan)

    # ── 2. Budget ─────────────────────────────────────────────────────────────
    budget = decide(plan)
    level  = budget["level"]   # "simple" | "medium" | "complex"

    # ── 3. Memory ─────────────────────────────────────────────────────────────
    knowledge: list[str] = []
    if plan["memory"] and budget["memory"]:
        _header("Memory")
        knowledge  = _memory.recall(user_input)
        print(f"  {len(knowledge)} memories.")

    # ── 3b. Knowledge Graph ───────────────────────────────────────────────────
    kg_context = ""
    if plan["memory"]:
        first_word = user_input.split()[0].lower() if user_input.split() else ""
        kg_context = _kg.query(first_word)

    # ── 3c. Session History ───────────────────────────────────────────────────
    session_ctx = _session.build()

    # ── 4&5. Planner + Reasoner (parallel) ────────────────────────────────────
    task_plan = ""
    reasoning = ""
    need_plan   = plan["mode"] == "deep"
    need_reason = plan["reasoning"] and budget["reasoning"]

    if need_plan or need_reason:
        _header("Planner + Reasoner")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = {}
            if need_plan:   futures["plan"]   = pool.submit(create_plan, user_input)
            if need_reason: futures["reason"] = pool.submit(reason, user_input)
            if "plan"   in futures: task_plan = futures["plan"].result()
            if "reason" in futures: reasoning = futures["reason"].result()

    # ── 5b. Execution Loop (deep tasks only) ──────────────────────────────────
    exec_trace = ""
    if need_plan and task_plan:
        _header("Execution Loop")
        exec_trace = run_execution_loop(user_input, task_plan)
        if exec_trace:
            print(f"  {exec_trace.count('✓')} steps completed.")
        else:
            print("  Single-step plan — loop skipped.")

    # ── 5c. Tool Use (skipped for fast tasks) ─────────────────────────────────
    tool_results = run_tools_if_needed(
        user_input,
        context=session_ctx + "\n" + reasoning,
        plan_mode=plan["mode"],
    )

    # ── 6. Context Assembly ───────────────────────────────────────────────────
    extra_parts = []
    if kg_context:
        extra_parts.append(f"KNOWLEDGE GRAPH:\n{kg_context}")
    if session_ctx:
        extra_parts.append(f"SESSION:\n{session_ctx}")
    if tool_results:
        extra_parts.append(f"TOOLS:\n{tool_results}")
    if exec_trace:
        extra_parts.append(f"EXECUTION TRACE:\n{exec_trace}")

    context = _context.build(
        question=user_input,
        memory=knowledge,
        plan=task_plan,
        reasoning=reasoning,
    )
    if extra_parts:
        context = context + "\n\n" + "\n\n".join(extra_parts)

    # ── 7. Final Answer (streamed) ────────────────────────────────────────────
    _header("Thinking")
    final_prompt = (
        f"You are AeroMind — a lightweight local intelligence system.\n\n"
        f"Task: {user_input}\n\n"
        f"Context:\n{context}\n\n"
        f"Budget: {budget['max_tokens']} tokens\n\n"
        "Think like an engineer. Be accurate, concise, no unnecessary complexity."
    )
    answer = think_fast(final_prompt, level=level)

    # ── 8&9. Critic + Confidence + Reflection — all parallel ──────────────────
    _header("Post-Processing")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = {}
        if plan["critic"] and budget["critic"]:
            futures["critic"] = pool.submit(critique, answer)
        futures["confidence"] = pool.submit(check, answer)
        futures["reflect"]    = pool.submit(
            reflect, user_input, task_plan, reasoning, answer, "", ""
        )
        critic_out     = futures["critic"].result()     if "critic"     in futures else ""
        confidence_out = futures["confidence"].result()
        reflection_out = futures["reflect"].result()

    print(f"  Confidence: {confidence_out[:80]}")

    # ── 9b. Confidence-Gated Retry ────────────────────────────────────────────
    answer, was_retried = maybe_retry(
        original_answer=answer,
        confidence_text=confidence_out,
        critic_text=critic_out,
        original_prompt=final_prompt,
        level=level,
    )
    if was_retried:
        # Re-run confidence after retry
        confidence_out = check(answer)

    # ── 10. Memory Consolidation ──────────────────────────────────────────────
    _header("Memory")
    _session.add_turn(user_input, answer)

    memory_text = (
        f"User: {user_input}\nAnswer: {answer}\n"
        f"Reflection: {reflection_out}\nConfidence: {confidence_out}"
    )
    _memory.remember(memory_text)

    # KG learning only for memory-enabled turns (saves an LLM call otherwise)
    if plan["memory"]:
        added = _kg.learn(answer)
        print(f"  KG: +{added} edges. Total: {_kg.stats()}")

    log_to_json({"q": user_input, "cat": plan["category"], "retry": was_retried})

    # ── Sparse activation feedback ────────────────────────────────────────────
    confidence_score = _parse_confidence(confidence_out)
    active_mods = [
        m for m, active in [
            ("reasoning", need_reason),
            ("memory",    plan["memory"]),
            ("critic",    plan["critic"] and budget["critic"]),
            ("plan",      need_plan),
            ("reflection",True),
            ("tools",     bool(tool_results)),
        ] if active
    ]
    _sparse.record(plan["category"], active_mods, confidence_score)

    # ── Session identity tracking ─────────────────────────────────────────────
    _identity.record_turn(
        category=plan["category"],
        confidence=confidence_score,
        topic=user_input[:60],
    )

    # ── Cache stats ───────────────────────────────────────────────────────────
    stats = cache_stats()
    print(f"\n[Cache] calls={stats['calls']}  hits={stats['hits']}  "
          f"tokens_saved≈{stats['tokens_saved']}")

    return answer


# ── Startup ────────────────────────────────────────────────────────────────────

_BANNER = """
╔════════════════════════════════════════════╗
║             AeroMind  v0.4                 ║
║        Local Cognitive Architecture        ║
║            Qwen2.5 1.5B · CPU              ║
╠════════════════════════════════════════════╣
║  Scheduler  · Sparse Activation            ║
║  Knowledge Graph  · Session Memory         ║
║  Planner  · Execution Loop  · Reasoner     ║
║  Tool Use  · Critic  · Confidence Retry    ║
║  Reflection  · Sleep Cycle  · Identity     ║
╠════════════════════════════════════════════╣
║  API: uvicorn api.server:app --port 8000   ║
╚════════════════════════════════════════════╝
"""

if __name__ == "__main__":
    print(_BANNER)
    SessionIdentity.print_history()

    while True:
        user = input("\nUser: ").strip()
        if not user:
            continue
        if user.lower() in ("exit", "quit"):
            print("\nAeroMind shutting down.")
            break
        if user.lower() == "sparse report":
            import json
            print(json.dumps(_sparse.report(), indent=2))
            continue
        if user.lower() == "sleep now":
            result = _consolidator.run()
            print(result)
            continue

        response = run_aeromind(user)
        print("\n\n── FINAL RESPONSE ──")
        print(response)


def main_cli():
    """Entry point for `aeromind` console script (pyproject.toml)."""
    if __name__ != "__main__":
        # Re-run the startup block when called as a script
        print(_BANNER)
        SessionIdentity.print_history()
        while True:
            user = input("\nUser: ").strip()
            if not user:
                continue
            if user.lower() in ("exit", "quit"):
                print("\nAeroMind shutting down.")
                break
            if user.lower() == "sparse report":
                import json
                print(json.dumps(_sparse.report(), indent=2))
                continue
            if user.lower() == "sleep now":
                result = _consolidator.run()
                print(result)
                continue
            response = run_aeromind(user)
            print("\n\n── FINAL RESPONSE ──")
            print(response)
