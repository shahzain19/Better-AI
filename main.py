"""
AeroMind — Main Cognitive Loop  (v0.9)
=======================================

Research problems addressed — full map:

  P1  Models overqualified       ✓ router + scheduler reasoning gate
  P2  Starts from zero           ✓ semantic cache + persistent vector memory
  P3  Token waste                ✓ adaptive output budget estimation
  P4  Retrieval too late         ✓ prefetch layer (all retrieval before LLM)
  P5  Hardware as infinite       ✓ async post-turn writes (fire-and-forget)
  P5b Idle CPU / request ordering✓ request_queue.py — priority queue (passthrough for CLI)
  P6  Same pipeline for all      ✓ category-aware dynamic pipeline
  P7  Doesn't stop thinking      ✓ early-exit execution loop
  P8  Repeated requests          ✓ semantic response cache
  P9  Monolithic model           ✓ fast_path: arithmetic/time/KG with zero LLM
  P11 Hybrid symbolic+neural     ✓ symbolic.py — AST solver, units, equations, dates

  R2  KV cache explosion         ✓ adaptive num_ctx from actual prompt length
  R3  Repeated prompt work       ✓ exact + semantic cache in brain.py
  R4  Most prompts don't need huge model ✓ dynamic model routing in brain.py
  R5  Static inference           ✓ sparse activation + scheduler gate
  R6  Context window waste       ✓ relevance-scored sentence selection in context.py
  R7  Context dedup              ✓ cross-section Jaccard dedup in context.py
  R9  One token at a time        ✓ session compression is now extractive (no LLM)
  R9b Draft-then-refine          ✓ draft_refine.py — silent draft + coverage gate
  R10 Reasoning overkill         ✓ _needs_reasoning() gate in scheduler
  R11 KV fragmentation           ✓ adaptive ctx allocation (fits prompt exactly) + num_keep prefix pinning
  R12 World model (Tier 3)       ✓ world_model.py — persistent domain state
  R13 Memory bandwidth (R1)      ✓ use_mmap / use_mlock / numa options wired into every Ollama call
  R14 Adaptive reasoning depth   ✓ adaptive_depth.py — learns min depth per category
  R15 Weight loading (R12)       ✓ MODEL_QUANT documents quant tier; use_mmap reduces load cost
"""

import atexit
import concurrent.futures
import time

from core.brain import think_fast, cache_stats
from core import cli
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
from cognition.prefetch import prefetch
from cognition.fast_path import try_fast_answer

from memory.vector_memory import VectorMemory
from memory.knowledge_graph import KnowledgeGraph
from memory.session import SessionMemory
from memory.consolidation import MemoryConsolidation
from memory.identity import SessionIdentity
from memory.json_memory import save as log_to_json
from memory.async_writer import submit as async_write, flush as flush_writes

from tools.tool_router import run_tools_if_needed, _set_memory_refs

from cognition.world_model import WorldModelManager
from cognition.adaptive_depth import AdaptiveDepth
from cognition.draft_refine import draft_then_refine, should_draft
from cognition.request_queue import RequestQueue, estimate_priority


# ── Singletons ────────────────────────────────────────────────────────────────
_memory       = VectorMemory()
_kg           = KnowledgeGraph()
_session      = SessionMemory()
_context      = ContextManager()
_sparse       = SparseActivation()
_consolidator = MemoryConsolidation()
_identity     = SessionIdentity()
_world_model  = WorldModelManager()
_adaptive_depth = AdaptiveDepth()
_req_queue    = RequestQueue(passthrough=True)   # passthrough for CLI; API uses queue mode

_set_memory_refs(_memory, _kg)
_consolidator.start_background()
atexit.register(lambda: (_identity.save(), flush_writes(timeout=3.0)))


# ── KG keyword extractor ──────────────────────────────────────────────────────

def _kg_keywords(text: str) -> list[str]:
    import re
    stop = {
        "what","how","why","when","where","who","is","are","was","the","a","an",
        "of","to","in","for","on","with","do","does","can","could","would",
        "should","i","me","my","you","it","its","this","that","be","been",
        "have","has","had","will","get","make","use","tell","give","show","explain",
    }
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return [w for w in words if w not in stop][:3]


# ── Core loop ─────────────────────────────────────────────────────────────────

def run_aeromind(user_input: str) -> str:
    t_start = time.monotonic()

    # ══ P9: Zero-LLM fast answer ═══════════════════════════════════════════════
    # Try to answer with pure computation before touching the model at all.
    # Handles arithmetic, time, and KG definition lookups.
    fast = try_fast_answer(user_input, kg=_kg)
    if fast is not None:
        cli.phase("Fast Path")
        cli.phase_done("zero LLM calls")
        turn_ms = int((time.monotonic() - t_start) * 1000)
        cli.answer_footer("fast_path", "instant", 0, False, cache_stats(), turn_ms)
        # Still store session turn for continuity
        async_write(_session.add_turn, user_input, fast)
        async_write(log_to_json, {"q": user_input, "cat": "fast_path", "retry": False})
        return fast

    # ══ 1. Schedule (zero LLM for ~90% via keyword router) ════════════════════
    cli.phase("Scheduling")
    plan = schedule(user_input)
    plan = _sparse.override(plan)
    cli.phase_done(f"{plan['category']} → {plan['mode']} reasoning={plan['reasoning']}")

    # ══ 2. Initial budget estimate ════════════════════════════════════════════
    budget    = decide(plan, question=user_input)
    level     = budget["level"]
    is_simple = (level == "simple")

    # ══ 3. P4: Pre-fetch ALL retrieval before any LLM call ════════════════════
    # Vector memory, KG, and session context all run in parallel here.
    # By the time the reasoner fires, context is already assembled.
    cli.phase("Prefetch")
    prefetched = prefetch(
        question=user_input,
        plan=plan,
        budget=budget,
        memory=_memory,
        kg=_kg,
        session=_session,
        kg_keywords_fn=_kg_keywords,
    )
    knowledge   = prefetched.knowledge
    kg_context  = prefetched.kg_context
    session_ctx = prefetched.session_ctx
    cli.phase_done(
        f"mem={len(knowledge)} kg={'✓' if kg_context else '✗'}"
        if prefetched.fetched else "skipped"
    )

    # ══ 4. Reason → Plan (reasoner now gated by scheduler) ════════════════════
    task_plan = ""
    reasoning = ""
    need_plan   = (plan["mode"] == "deep")
    need_reason = (plan["reasoning"] and budget["reasoning"])

    # ── R14: Adaptive depth — can skip plan if history shows it's not needed ──
    if need_plan and _adaptive_depth.should_skip_plan(plan["category"], user_input):
        need_plan = False
        cli.phase_done_extra("adaptive_depth: plan skipped (learned)")  if hasattr(cli, 'phase_done_extra') else None

    if need_reason:
        cli.phase("Reasoning")
        with cli.Spinner("decomposing…"):
            reasoning = reason(user_input)
        cli.phase_done(f"{len(reasoning.split())} words")

    if need_plan:
        cli.phase("Planning")
        with cli.Spinner("building plan…"):
            task_plan = create_plan(user_input, reasoning)
        # Refine budget now that we have step count
        budget = decide(plan, question=user_input, plan_text=task_plan)
        cli.phase_done()

    # ══ 5. Execution loop (early-exit enabled) ════════════════════════════════
    exec_trace = ""
    if need_plan and task_plan:
        cli.phase("Executing")
        # R14: Adaptive depth — cap max steps based on learned history
        rec_steps = _adaptive_depth.recommend(plan["category"], user_input)
        exec_trace = run_execution_loop(user_input, task_plan, max_steps_override=rec_steps)
        steps_done = exec_trace.count("✓")
        early      = "⚡" in exec_trace
        cli.phase_done(f"{steps_done} steps" + (" early-exit" if early else "") + f" (budget={rec_steps})")

    # ══ 5b. Tool use (keyword-first) ══════════════════════════════════════════
    tool_results = run_tools_if_needed(
        user_input,
        context=session_ctx + "\n" + reasoning,
        plan_mode=plan["mode"],
    )

    # ══ 6. Context assembly (deterministic truncation, zero LLM) ══════════════
    context = _context.build(
        question=user_input,
        memory=knowledge,
        plan=task_plan,
        reasoning=reasoning,
        session=session_ctx,
    )
    extras = []
    if kg_context:
        extras.append(f"KNOWLEDGE GRAPH:\n{kg_context}")
    if tool_results:
        extras.append(f"TOOL RESULTS:\n{tool_results}")
    if exec_trace:
        extras.append(f"EXECUTION TRACE:\n{exec_trace[:600]}")
    # R12: World model context — inject persistent domain state
    world_ctx = _world_model.get_context()
    if world_ctx:
        extras.append(world_ctx)
    if extras:
        context = context + "\n\n" + "\n\n".join(extras)

    # ══ 7. Final answer (streamed, with draft-then-refine for complex) ════════
    cli.phase("Thinking")
    print()

    final_prompt = (
        "You are AeroMind, a precise and direct AI assistant.\n"
        "Rules: accurate, concise, cite reasoning, flag uncertainty. No padding.\n\n"
        f"QUESTION: {user_input}\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"OUTPUT BUDGET: {budget['max_tokens']} tokens\n\n"
        "ANSWER:"
    )

    # R9b: Draft-then-refine — for complex questions without an exec trace,
    # generate a silent draft first and check coverage before streaming.
    answer, draft_mode = draft_then_refine(
        question=user_input,
        context=context,
        full_prompt=final_prompt,
        level=level,
        exec_trace=exec_trace,
    )
    if draft_mode != "full":
        cli.phase_done(f"draft_mode={draft_mode}")

    # ══ 8. Post-processing (parallel, skipped for simple) ════════════════════
    critic_out     = ""
    confidence_out = "confidence: 80"
    reflection_out = ""

    if not is_simple:
        cli.phase("Post-processing")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures: dict = {}
            if plan["critic"] and budget["critic"]:
                futures["critic"]  = pool.submit(critique, answer)
            futures["reflect"] = pool.submit(
                reflect, user_input, task_plan, reasoning, answer, "", ""
            )
            critic_out     = futures["critic"].result() if "critic" in futures else ""
            confidence_out = check(answer, critic_out)
            reflection_out = futures["reflect"].result()

        conf_score = _parse_confidence(confidence_out)
        cli.phase_done(f"confidence={conf_score}")

    # ══ 9. Confidence-gated retry ════════════════════════════════════════════
    answer, was_retried = maybe_retry(
        original_answer=answer,
        confidence_text=confidence_out,
        critic_text=critic_out,
        original_prompt=final_prompt,
        level=level,
    )
    if was_retried:
        confidence_out = check(answer, critic_out)

    # ══ 10. P5: Fire-and-forget async memory writes ═══════════════════════════
    # These never block the response. The user sees the answer immediately.
    cli.phase("Memory")
    cli.phase_done("async")

    memory_text = (
        reflection_out if reflection_out
        else f"Q: {user_input}\nA: {answer[:400]}"
    )

    async_write(_session.add_turn, user_input, answer)
    async_write(_memory.remember, memory_text)
    if plan["memory"]:
        async_write(_kg.learn, answer)
    async_write(log_to_json, {"q": user_input, "cat": plan["category"], "retry": was_retried, "draft_mode": draft_mode})
    # R12: Update world model in background
    async_write(_world_model.update, user_input, answer, plan["category"])

    # ══ Sparse + identity + adaptive depth feedback (synchronous, cheap) ═══════
    confidence_score = _parse_confidence(confidence_out)
    active_mods = [
        m for m, active in [
            ("reasoning",  need_reason),
            ("memory",     plan["memory"]),
            ("critic",     plan["critic"] and budget["critic"]),
            ("plan",       need_plan),
            ("reflection", not is_simple),
            ("tools",      bool(tool_results)),
        ] if active
    ]
    _sparse.record(plan["category"], active_mods, confidence_score)
    _identity.record_turn(
        category=plan["category"],
        confidence=confidence_score,
        topic=user_input[:60],
    )
    # R14: Record execution depth vs confidence for adaptive depth learning
    steps_used = exec_trace.count("✓") if exec_trace else 0
    _adaptive_depth.record(
        category=plan["category"],
        question=user_input,
        steps_used=steps_used,
        confidence=float(confidence_score),
        retried=was_retried,
    )

    # ══ Stats footer ═══════════════════════════════════════════════════════════
    turn_ms = int((time.monotonic() - t_start) * 1000)
    cli.answer_footer(
        category=plan["category"],
        level=level,
        budget=budget["max_tokens"],
        retried=was_retried,
        cache_stats=cache_stats(),
        turn_ms=turn_ms,
    )

    return answer


# ── CLI REPL ──────────────────────────────────────────────────────────────────

def _repl() -> None:
    from memory.identity import SessionIdentity
    print(cli.BANNER)
    SessionIdentity.print_history()

    while True:
        try:
            print()
            user = input(f"{cli.bold(cli.cyan('You'))} › ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{cli.grey('Shutting down…')}")
            break

        if not user:
            continue
        if user.lower() in ("exit", "quit", "q"):
            print(cli.grey("Shutting down."))
            break

        if user.lower() == "sparse report":
            import json; print(json.dumps(_sparse.report(), indent=2))
            continue
        if user.lower() == "sleep now":
            print(_consolidator.run()); continue
        if user.lower() == "cache stats":
            import json; print(json.dumps(cache_stats(), indent=2))
            continue
        if user.lower() == "world model":
            import json; print(json.dumps(_world_model.dump(), indent=2))
            continue
        if user.lower() == "world reset":
            _world_model.reset()
            print(cli.grey("World model cleared."))
            continue
        if user.lower() == "depth report":
            import json; print(json.dumps(_adaptive_depth.report(), indent=2))
            continue
        if user.lower() == "queue stats":
            import json; print(json.dumps(_req_queue.stats(), indent=2))
            continue
        if user.lower() == "help":
            print(cli.cyan("Commands:"))
            cmds = [
                ("sparse report",  "learned module effectiveness per category"),
                ("sleep now",      "run memory consolidation now"),
                ("cache stats",    "exact + semantic cache hit rates"),
                ("world model",    "show persistent domain model (entities, facts)"),
                ("world reset",    "clear world model (new project/domain)"),
                ("depth report",   "adaptive reasoning depth stats per category"),
                ("queue stats",    "request queue stats (priority distribution)"),
                ("exit / q",       "shutdown"),
            ]
            for cmd, desc in cmds:
                print(f"  {cli.bold(cmd):25s} {cli.grey(desc)}")
            continue

        cli.divider()
        response = run_aeromind(user)
        cli.answer_header()
        print(response)


if __name__ == "__main__":
    _repl()


def main_cli():
    """Entry point for `aeromind` console script."""
    _repl()
