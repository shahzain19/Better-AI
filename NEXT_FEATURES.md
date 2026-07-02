# AeroMind — Next Features

> Ranked by research value and implementation effort.
> Each feature is a discrete module that plugs into the existing pipeline.

---

## Tier 1 — High Impact, Doable Now ✅

### 1. ✅ Knowledge Graph (`memory/knowledge_graph.py`)
Extracts (subject, relation, object) triples from every answer via LLM.  
Persisted as `data/knowledge_graph.json`. Queried via fuzzy concept lookup with N-hop traversal.  
Injected into context alongside vector memory on every turn.

---

### 2. ✅ Reflection Loop (`cognition/reflection.py`)
Runs in parallel with Critic and Confidence after each answer.  
Reviews plan quality, missed reasoning, answer alignment, and extracts one lesson.  
Stored in vector memory so future turns benefit from past mistakes.

---

### 3. ✅ Tool Use Engine (`tools/tool_router.py`)
Tools: `calculator`, `python`, `memory`, `knowledge`, `time`.  
LLM decides if tools are needed using `TOOL: name | input` format.  
Results injected into context before final answer generation.

---

### 4. ✅ Conversation History Compression (`memory/session.py`)
Rolling in-memory session with configurable raw turn limit (3000 chars).  
Older turns compressed to a summary; last 3 turns kept raw.  
Injected into every prompt for multi-turn coherence.

---

### 5. ✅ Streaming REST API (`api/server.py`)
FastAPI + Server-Sent Events. Full cognitive loop streamed token-by-token.  
Endpoints: `/chat`, `/chat/simple`, `/memory`, `/graph/stats`, `/graph/query`, `/session`.  
Run: `python -m uvicorn api.server:app --host 0.0.0.0 --port 8000`

---

## Tier 2 — Medium Complexity ✅

### 6. ✅ Sparse Activation Controller (`cognition/sparse.py`)
Tracks confidence delta per module per category via EMA.
Once ≥5 observations, skips modules that consistently hurt or don't help.
CLI: type `sparse report` to see learned stats. Saves LLM calls as it learns.

---

### 7. ✅ Memory Sleep Cycle (`memory/consolidation.py`)
Background thread runs every 5 min. Three passes:
- Dedup: cosine sim ≥ 0.92 → LLM merges pair into one canonical entry.
- Prune: entries with low-confidence markers deleted.
- Runs silently; CLI: type `sleep now` to trigger manually. API: `POST /memory/sleep`.

---

### 8. ✅ Multi-Step Planner with Execution (`cognition/executor_loop.py`)
Deep tasks run a full plan→execute→observe loop (max 6 steps).
Each step can invoke a tool or the LLM. Failed steps trigger one retry + optional re-plan.
Trace injected into final answer context as grounded evidence.

---

### 9. ✅ Confidence-Gated Retry (`cognition/retry.py`)
Parses numeric score from confidence output. If below threshold (default 55),
automatically retries with critic feedback injected. One retry max. Never fires on simple tasks.

---

### 10. ✅ Persistent Session Identity (`memory/identity.py`)
UUID per session. Tracks: turns, categories, confidence trend, topics.
Appended to `data/sessions.json` as JSONL on exit. Shown at startup.
API: `GET /identity/history`.

---

## Tier 3 — Research Frontier

### 11. Hybrid Symbolic + Neural Reasoning
Pair the LLM with a symbolic solver (Z3, Prolog fragment) for tasks with hard constraints  
(scheduling, logic puzzles, constraint satisfaction).  
LLM handles language; solver handles formal verification.

---

### 12. World Model (`cognition/world_model.py`)
Maintain a persistent model of the current problem domain —  
entities, states, relationships, and known facts.  
Update after each answer. Use during reasoning to simulate outcomes.

---

### 13. Hierarchical Planning
Two-level planner: high-level goals decompose into sub-goals,  
each sub-goal gets its own mini cognitive loop.  
Enables complex multi-day autonomous workflows.

---

### 14. Adaptive Reasoning Depth
Track per-query: reasoning steps used vs. answer quality.  
Over time, learn the minimum reasoning depth needed for each task category.  
Trade off quality for speed intelligently.

---

### 15. Local Fine-Tuning Adapter (`training/adapter.py`)
Collect (question, best_answer, critic_feedback) triples from high-confidence turns.  
Periodically fine-tune a LoRA adapter on top of the base model using `unsloth` or `llama.cpp`.  
**Why:** The system literally improves its own model weights over time.

---

## Infrastructure

| Item | Description |
|------|-------------|
| `tests/` | Unit tests for each cognition module using `pytest` |
| `logs/session_log.jsonl` | Append-only JSONL log of every turn with timings |
| `config/profiles.yaml` | User-editable YAML for scheduler profiles and budgets |
| `Dockerfile` | Containerised deployment with Ollama sidecar |
| `monitor.py` | Live dashboard showing cache hit rate, avg latency, memory size |

---

## Version Targets

| Version | Milestone |
|---------|-----------|
| v0.2 | ✅ Restructured architecture, parallel planner/reasoner, inference cache |
| v0.3 | ✅ Knowledge graph + reflection loop + tool use + session memory + API |
| v0.4 | ✅ Sparse activation + sleep cycle + execution loop + retry + identity + speed optimisations |
| v0.5 | Tier 3: Hybrid symbolic reasoning + world model |
| v0.6 | Hierarchical planning + adaptive reasoning depth |
| v1.0 | Local fine-tuning adapter (LoRA self-improvement) |
