"""
api/server.py — Streaming REST API for AeroMind.

Endpoints:
  POST /chat          — run full cognitive loop, stream tokens via SSE
  POST /chat/simple   — skip planner/reasoner, fast single LLM call
  GET  /memory        — list recent memories
  GET  /graph/stats   — knowledge graph node/edge counts
  GET  /graph/query?concept=<c> — query knowledge graph
  GET  /session       — current session summary
  DELETE /session     — clear session memory
  GET  /health        — liveness check

Run:
  python -m uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import json
from typing import AsyncGenerator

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
from memory.vector_memory import VectorMemory
from memory.knowledge_graph import KnowledgeGraph
from memory.session import SessionMemory
from memory.json_memory import save as log_to_json, get_recent
from tools.tool_router import run_tools_if_needed, _set_memory_refs

import concurrent.futures
import ollama
from config.settings import MODEL_FAST, NUM_THREADS, KEEP_ALIVE

# ── Singletons ────────────────────────────────────────────────────────────────
_memory   = VectorMemory()
_kg       = KnowledgeGraph()
_session  = SessionMemory()
_context  = ContextManager()
_set_memory_refs(_memory, _kg)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AeroMind API",
    description="Local cognitive AI — streaming REST interface",
    version="0.3.0",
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


# ── Streaming helpers ─────────────────────────────────────────────────────────

def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def _stream_tokens(prompt: str) -> AsyncGenerator[str, None]:
    """Run Ollama streaming in a thread and yield SSE events."""
    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _run():
        try:
            stream = ollama.chat(
                model=MODEL_FAST,
                messages=[
                    {"role": "system", "content": "You are AeroMind — a lightweight local intelligence system. Think like an engineer. Be accurate and concise."},
                    {"role": "user",   "content": prompt},
                ],
                stream=True,
                options={"num_thread": NUM_THREADS, "keep_alive": KEEP_ALIVE},
            )
            for chunk in stream:
                token = chunk["message"]["content"]
                asyncio.run_coroutine_threadsafe(queue.put(token), loop)
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)  # sentinel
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

    # Send final assembled answer
    answer = "".join(full)
    yield _sse({"type": "done", "content": answer})


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_FAST, **cache_stats()}


@app.post("/chat")
async def chat(req: ChatRequest):
    """
    Full cognitive loop with streaming token output.
    Returns Server-Sent Events: {type: token|status|done, content: str}
    """
    async def _generate() -> AsyncGenerator[str, None]:
        user_input = req.message

        # ── status events ─────────────────────────────────────────────────────
        yield _sse({"type": "status", "content": "scheduling"})
        plan   = schedule(user_input)
        budget = decide(plan)

        yield _sse({"type": "status", "content": "memory_retrieval"})
        knowledge: list[str] = []
        if plan["memory"] and budget["memory"]:
            knowledge = _memory.recall(user_input)

        # Knowledge graph context
        kg_context = _kg.query(user_input.split()[0] if user_input.split() else "")

        # Session history
        session_ctx = _session.build()

        # ── parallel plan + reason ────────────────────────────────────────────
        task_plan = ""
        reasoning = ""
        need_plan   = plan["mode"] == "deep"
        need_reason = plan["reasoning"] and budget["reasoning"]

        if need_plan or need_reason:
            yield _sse({"type": "status", "content": "planning_reasoning"})
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = {}
                if need_plan:   futures["plan"]   = pool.submit(create_plan, user_input)
                if need_reason: futures["reason"] = pool.submit(reason, user_input)
                if "plan"   in futures: task_plan = futures["plan"].result()
                if "reason" in futures: reasoning = futures["reason"].result()

        # ── tool use ──────────────────────────────────────────────────────────
        yield _sse({"type": "status", "content": "tool_check"})
        tool_results = run_tools_if_needed(user_input, session_ctx + reasoning, plan_mode=plan.get("mode", "fast"))

        # ── context assembly ──────────────────────────────────────────────────
        extra_parts = []
        if kg_context:
            extra_parts.append(f"KNOWLEDGE GRAPH:\n{kg_context}")
        if session_ctx:
            extra_parts.append(f"SESSION HISTORY:\n{session_ctx}")
        if tool_results:
            extra_parts.append(f"TOOL RESULTS:\n{tool_results}")

        context = _context.build(
            question=user_input,
            memory=knowledge,
            plan=task_plan,
            reasoning=reasoning,
        )
        if extra_parts:
            context = context + "\n\n" + "\n\n".join(extra_parts)

        # ── stream final answer ───────────────────────────────────────────────
        yield _sse({"type": "status", "content": "generating"})

        prompt = f"""You are AeroMind — a lightweight local intelligence system.

Task:
{user_input}

Compressed Context:
{context}

Compute Budget: {budget["max_tokens"]} tokens

Instructions:
- Think like an engineer
- Be technically accurate
- State assumptions clearly
- Avoid unnecessary complexity

Provide the final answer."""

        answer = ""
        async for event in _stream_tokens(prompt):
            parsed = json.loads(event.replace("data: ", "").strip())
            if parsed["type"] == "done":
                answer = parsed["content"]
            yield event

        # ── post-answer: critic, confidence, reflection, memory ───────────────
        yield _sse({"type": "status", "content": "post_processing"})

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = {}
            if plan["critic"] and budget["critic"]:
                futures["critic"] = pool.submit(critique, answer)
            futures["confidence"] = pool.submit(check, answer)
            futures["reflect"] = pool.submit(
                reflect, user_input, task_plan, reasoning, answer, "", ""
            )
            critic_out     = futures["critic"].result()     if "critic"     in futures else ""
            confidence_out = futures["confidence"].result()
            reflection_out = futures["reflect"].result()

        # ── memory consolidation ──────────────────────────────────────────────
        _session.add_turn(user_input, answer)

        memory_text = (
            f"User: {user_input}\n\nAnswer: {answer}\n\n"
            f"Reflection: {reflection_out}\n\nConfidence: {confidence_out}"
        )
        _memory.remember(memory_text)
        _kg.learn(answer)
        log_to_json({"question": user_input, "answer": answer, "category": plan["category"]})

        yield _sse({
            "type": "meta",
            "content": {
                "plan":       plan,
                "budget":     budget,
                "confidence": confidence_out,
                "reflection": reflection_out,
                "critic":     critic_out,
                "kg_stats":   _kg.stats(),
                "cache":      cache_stats(),
            },
        })

    return StreamingResponse(_generate(), media_type="text/event-stream")


@app.post("/chat/simple")
async def chat_simple(req: ChatRequest):
    """Fast path — no planner, no reasoner, direct LLM call. Streamed."""
    async def _generate():
        async for event in _stream_tokens(req.message):
            yield event
    return StreamingResponse(_generate(), media_type="text/event-stream")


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
    return {
        "summary": _session.build(),
        "turn_count": _session.turn_count(),
    }


@app.delete("/session")
def clear_session():
    global _session
    _session = SessionMemory()
    return {"status": "session cleared"}


# ── Tier 2 endpoints ──────────────────────────────────────────────────────────

@app.post("/memory/sleep")
def trigger_sleep():
    """Manually trigger memory consolidation / sleep cycle."""
    from memory.consolidation import MemoryConsolidation
    c = MemoryConsolidation()
    result = c.run()
    return result


@app.get("/sparse/report")
def sparse_report():
    """Show learned module effectiveness per category."""
    from cognition.sparse import SparseActivation
    return SparseActivation().report()


@app.get("/identity/history")
def identity_history(limit: int = Query(default=10, le=50)):
    """Past session summaries."""
    from memory.identity import SessionIdentity
    return {"sessions": SessionIdentity.load_recent(limit)}
