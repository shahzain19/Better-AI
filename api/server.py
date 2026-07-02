"""
api/server.py — Streaming REST API for AeroMind (v0.8)

Backported from main.py:
  - fast_path (zero-LLM answers)
  - prefetch (parallel retrieval before first LLM call)
  - async_writer (fire-and-forget memory writes)
  - sparse activation override
  - confidence-gated retry
  - world model context injection
  - adaptive depth step budgeting

Endpoints:
  POST /chat              — full cognitive loop, SSE streaming
  POST /chat/simple       — direct LLM, no pipeline
  GET  /health            — liveness + cache stats
  GET  /memory            — recent log entries
  GET  /graph/stats       — KG node/edge counts
  GET  /graph/query?concept=X — KG subgraph
  GET  /session           — current session summary
  DELETE /session         — clear session
  POST /memory/sleep      — trigger consolidation
  GET  /sparse/report     — sparse activation stats
  GET  /identity/history  — past session summaries
  GET  /world/model       — current world model
  DELETE /world/model     — reset world model
  GET  /depth/report      — adaptive depth stats
  GET  /monitor           — all stats as JSON (same as monitor.py --json)

SSE event types: status | token | done | meta | error
"""

import asyncio
import json
import concurrent.futures
from typing import AsyncGenerator

import ollama
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# ── AeroMind internals ────────────────────────────────────────────────────────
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
from cognition.retry import maybe_retry, _parse_confidence
from cognition.prefetch import prefetch
from cognition.fast_path import try_fast_answer
from cognition.world_model import WorldModelManager
from cognition.adaptive_depth import AdaptiveDepth
from cognition.executor_loop import run_execution_loop
from cognition.draft_refine import draft_then_refine
from cognition.request_queue import RequestQueue, estimate_priority

from memory.vector_memory import VectorMemory
from memory.knowledge_graph import KnowledgeGraph
from memory.session import SessionMemory
from memory.json_memory import save as log_to_json, get_recent
from memory.async_writer import submit as async_write
from memory.identity import SessionIdentity
from memory.consolidation import MemoryConsolidation

from tools.tool_router import run_tools_if_needed, _set_memory_refs
from config.settings import MODEL_FAST, NUM_THREADS, KEEP_ALIVE

# ── Singletons ────────────────────────────────────────────────────────────────
_memory       = VectorMemory()
_kg           = KnowledgeGraph()
_session      = SessionMemory()
_context      = ContextManager()
_sparse       = SparseActivation()
_identity     = SessionIdentity()
_world_model  = WorldModelManager()
_adaptive_depth = AdaptiveDepth()
_consolidator = MemoryConsolidation()
# API uses queue mode with 2 workers — concurrent requests are priority-ordered
_req_queue    = RequestQueue(passthrough=False, workers=2)

_set_memory_refs(_memory, _kg)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AeroMind API",
    description="Local cognitive AI — streaming REST interface",
    version="0.8.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request models ────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    stream: bool = True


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


# ── Streaming helpers ─────────────────────────────────────────────────────────

def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def _stream_tokens(prompt: str) -> AsyncGenerator[str, None]:
    """Run Ollama streaming in a thread and yield SSE token events."""
    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _run():
        try:
            stream = ollama.chat(
                model=MODEL_FAST,
                messages=[
                    {"role": "system", "content": "You are AeroMind — a precise local AI. Be accurate and concise."},
                    {"role": "user",   "content": prompt},
                ],
                stream=True,
                options={"num_thread": NUM_THREADS, "keep_alive": KEEP_ALIVE},
            )
            for chunk in stream:
                token = chunk["message"]["content"]
                asyncio.run_coroutine_threadsafe(queue.put(token), loop)
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)
        except Exception as e:
            asyncio.run_coroutine_threadsafe(queue.put(f"ERROR:{e}"), loop)
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    loop.run_in_executor(executor, _run)

    full = []
    while True:
        token = await queue.get()
        if token is None:
            break
        if isinstance(token, str) and token.startswith("ERROR:"):
            yield _sse({"type": "error", "content": token[6:]})
            return
        full.append(token)
        yield _sse({"type": "token", "content": token})

    yield _sse({"type": "done", "content": "".join(full)})


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_FAST,
        "world_model": _world_model.stats(),
        **cache_stats(),
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    """
    Full cognitive loop with streaming token output.
    Matches main.py feature parity (v0.8): fast_path, prefetch,
    sparse, retry, world model, adaptive depth, async writes.
    """
    async def _generate() -> AsyncGenerator[str, None]:
        user_input = req.message

        # ── P9: Zero-LLM fast path ─────────────────────────────────────────
        fast = try_fast_answer(user_input, kg=_kg)
        if fast is not None:
            yield _sse({"type": "status", "content": "fast_path"})
            for token in fast:
                yield _sse({"type": "token", "content": token})
            yield _sse({"type": "done", "content": fast})
            async_write(_session.add_turn, user_input, fast)
            async_write(log_to_json, {"q": user_input, "cat": "fast_path", "retry": False})
            return

        # ── Schedule + sparse override ─────────────────────────────────────
        yield _sse({"type": "status", "content": "scheduling"})
        plan   = schedule(user_input)
        plan   = _sparse.override(plan)
        budget = decide(plan, question=user_input)
        level  = budget["level"]
        is_simple = (level == "simple")

        # ── P4: Parallel prefetch ──────────────────────────────────────────
        yield _sse({"type": "status", "content": "prefetch"})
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

        # ── Reason → Plan ──────────────────────────────────────────────────
        task_plan = ""
        reasoning = ""
        need_plan   = (plan["mode"] == "deep")
        need_reason = (plan["reasoning"] and budget["reasoning"])

        # Adaptive depth: skip plan if history shows it doesn't help
        if need_plan and _adaptive_depth.should_skip_plan(plan["category"], user_input):
            need_plan = False

        if need_reason or need_plan:
            yield _sse({"type": "status", "content": "planning"})
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = {}
                if need_reason: futures["reason"] = pool.submit(reason, user_input)
                if need_plan:   futures["plan"]   = pool.submit(create_plan, user_input, "")
                if "reason" in futures: reasoning  = futures["reason"].result()
                if "plan"   in futures:
                    task_plan = futures["plan"].result()
                    budget = decide(plan, question=user_input, plan_text=task_plan)

        # ── Execution loop ─────────────────────────────────────────────────
        exec_trace = ""
        if need_plan and task_plan:
            yield _sse({"type": "status", "content": "executing"})
            rec_steps = _adaptive_depth.recommend(plan["category"], user_input)
            exec_trace = run_execution_loop(user_input, task_plan, max_steps_override=rec_steps)

        # ── Tool use ───────────────────────────────────────────────────────
        yield _sse({"type": "status", "content": "tools"})
        tool_results = run_tools_if_needed(
            user_input,
            context=session_ctx + "\n" + reasoning,
            plan_mode=plan["mode"],
        )

        # ── Context assembly ───────────────────────────────────────────────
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
        world_ctx = _world_model.get_context()
        if world_ctx:
            extras.append(world_ctx)
        if extras:
            context = context + "\n\n" + "\n\n".join(extras)

        # ── Stream final answer (draft-then-refine for complex) ───────────
        yield _sse({"type": "status", "content": "generating"})

        final_prompt = (
            "You are AeroMind, a precise and direct AI assistant.\n"
            "Rules: accurate, concise, cite reasoning, flag uncertainty. No padding.\n\n"
            f"QUESTION: {user_input}\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"OUTPUT BUDGET: {budget['max_tokens']} tokens\n\n"
            "ANSWER:"
        )

        answer = ""
        # For non-complex or traced requests, use direct streaming
        # For complex untreated requests, draft_then_refine handles it
        draft_answer, draft_mode = draft_then_refine(
            question=user_input,
            context=context,
            full_prompt=final_prompt,
            level=level,
            exec_trace=exec_trace,
        )

        if draft_mode == "draft_direct":
            # Draft was good enough — yield it token by token
            for token in draft_answer:
                yield _sse({"type": "token", "content": token})
            yield _sse({"type": "done", "content": draft_answer})
            answer = draft_answer
        else:
            # draft_prefix or full — think_fast already streamed; capture answer
            # Since draft_then_refine calls think_fast internally (streamed),
            # tokens already printed to stdout. For API we need to re-stream.
            # Use _stream_tokens with the appropriate prompt.
            if draft_mode == "draft_prefix":
                stream_prompt = final_prompt   # draft already prepended in draft_refine
            else:
                stream_prompt = final_prompt

            async for event in _stream_tokens(stream_prompt):
                parsed = json.loads(event.replace("data: ", "").strip())
                if parsed["type"] == "done":
                    answer = parsed["content"]
                yield event

        # ── Post-processing ────────────────────────────────────────────────
        yield _sse({"type": "status", "content": "post_processing"})

        critic_out     = ""
        confidence_out = "confidence: 80"
        reflection_out = ""

        if not is_simple:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = {}
                if plan["critic"] and budget["critic"]:
                    futures["critic"]  = pool.submit(critique, answer)
                futures["reflect"] = pool.submit(
                    reflect, user_input, task_plan, reasoning, answer, "", ""
                )
                critic_out     = futures["critic"].result() if "critic" in futures else ""
                confidence_out = check(answer, critic_out)
                reflection_out = futures["reflect"].result()

        # ── Confidence-gated retry ─────────────────────────────────────────
        answer, was_retried = maybe_retry(
            original_answer=answer,
            confidence_text=confidence_out,
            critic_text=critic_out,
            original_prompt=final_prompt,
            level=level,
        )
        if was_retried:
            confidence_out = check(answer, critic_out)

        # ── P5: Async memory writes ────────────────────────────────────────
        memory_text = (
            reflection_out if reflection_out
            else f"Q: {user_input}\nA: {answer[:400]}"
        )
        async_write(_session.add_turn, user_input, answer)
        async_write(_memory.remember, memory_text)
        if plan["memory"]:
            async_write(_kg.learn, answer)
        async_write(log_to_json, {"q": user_input, "cat": plan["category"], "retry": was_retried})
        async_write(_world_model.update, user_input, answer, plan["category"])

        # ── Sparse + adaptive depth feedback ──────────────────────────────
        confidence_score = _parse_confidence(confidence_out)
        active_mods = [
            m for m, active in [
                ("reasoning",  need_reason),
                ("memory",     plan["memory"]),
                ("critic",     plan["critic"] and budget.get("critic", False)),
                ("plan",       need_plan),
                ("reflection", not is_simple),
                ("tools",      bool(tool_results)),
            ] if active
        ]
        _sparse.record(plan["category"], active_mods, confidence_score)
        _identity.record_turn(plan["category"], confidence_score, user_input[:60])

        steps_used = exec_trace.count("✓") if exec_trace else 0
        _adaptive_depth.record(
            category=plan["category"],
            question=user_input,
            steps_used=steps_used,
            confidence=float(confidence_score),
            retried=was_retried,
        )

        # ── Meta event ─────────────────────────────────────────────────────
        yield _sse({
            "type": "meta",
            "content": {
                "plan":        plan,
                "budget":      budget,
                "confidence":  confidence_out,
                "retried":     was_retried,
                "reflection":  reflection_out,
                "critic":      critic_out,
                "kg_stats":    _kg.stats(),
                "world_model": _world_model.stats(),
                "cache":       cache_stats(),
            },
        })

    return StreamingResponse(_generate(), media_type="text/event-stream")


@app.post("/chat/simple")
async def chat_simple(req: ChatRequest):
    """Fast path — no pipeline. Direct LLM call, streamed."""
    async def _generate():
        async for event in _stream_tokens(req.message):
            yield event
    return StreamingResponse(_generate(), media_type="text/event-stream")


# ── Memory ────────────────────────────────────────────────────────────────────

@app.get("/memory")
def get_memory(limit: int = Query(default=10, le=50)):
    return {"memories": get_recent(limit)}


@app.get("/graph/stats")
def graph_stats():
    return _kg.stats()


@app.get("/graph/query")
def graph_query(concept: str = Query(...)):
    result = _kg.query(concept)
    return {"concept": concept, "subgraph": result or "(no results)"}


@app.get("/session")
def get_session():
    return {"summary": _session.build(), "turn_count": _session.turn_count()}


@app.delete("/session")
def clear_session():
    global _session
    _session = SessionMemory()
    return {"status": "session cleared"}


# ── World model ───────────────────────────────────────────────────────────────

@app.get("/world/model")
def world_model_get():
    return _world_model.dump()


@app.delete("/world/model")
def world_model_reset():
    _world_model.reset()
    return {"status": "world model cleared"}


# ── Tier 2 / Tier 3 endpoints ─────────────────────────────────────────────────

@app.post("/memory/sleep")
def trigger_sleep():
    result = _consolidator.run()
    return result


@app.get("/sparse/report")
def sparse_report():
    return _sparse.report()


@app.get("/depth/report")
def depth_report():
    return _adaptive_depth.report()


@app.get("/queue/stats")
def queue_stats():
    """Request queue statistics — priority distribution, avg wait, promotions."""
    return _req_queue.stats()


@app.get("/identity/history")
def identity_history(limit: int = Query(default=10, le=50)):
    return {"sessions": SessionIdentity.load_recent(limit)}


@app.get("/monitor")
def monitor_json():
    """All stats as JSON — mirrors monitor.py --json output."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from monitor import collect_stats
    return collect_stats()
