# AeroMind — Full Codebase Reference

**Version:** 0.9 (current)
**Model:** Qwen2.5 1.5B via Ollama (local, CPU)
**Stack:** Python 3.11+, ChromaDB, sentence-transformers, networkx, FastAPI

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Turn Flow — What Happens Per Query](#turn-flow)
3. [Module Reference](#module-reference)
   - [core/](#core)
   - [cognition/](#cognition)
   - [memory/](#memory)
   - [tools/](#tools)
   - [api/](#api)
   - [config/](#config)
4. [Research Problems Addressed](#research-problems-addressed)
5. [Call Count by Mode](#call-count-by-mode)
6. [Data Files](#data-files)
7. [CLI Commands](#cli-commands)
8. [API Endpoints](#api-endpoints)
9. [Configuration Reference](#configuration-reference)
10. [Dependencies](#dependencies)

---

## Architecture Overview

AeroMind is a local cognitive AI architecture designed around one principle: **intelligence through design, not scale**. Every component exists to reduce wasted compute while preserving answer quality.

```
User Input
    │
    ├─► fast_path.py        Zero-LLM: symbolic solver → time → KG lookup
    │       └─► symbolic.py     AST arithmetic, linear equations, unit conversion,
    │                           date arithmetic, constraint checks, boolean expressions
    │
    ├─► router.py           Zero-LLM: keyword classifier → category
    ├─► scheduler.py        Picks which modules to activate (+ reasoning gate)
    ├─► request_queue.py    Priority-orders concurrent requests (fast before deep)
    ├─► token_budget.py     Estimates output tokens before generation
    │
    ├─► prefetch.py         Parallel: vector recall + KG + session (before LLM)
    │
    ├─► reasoner.py         LLM: structured task decomposition (5-point)
    ├─► planner.py          LLM: numbered execution plan (grounded in reasoner output)
    ├─► executor_loop.py    LLM: step-by-step execution, early-exit, adaptive depth
    ├─► adaptive_depth.py   Zero-LLM: learns min steps per (category, complexity)
    ├─► tool_router.py      Keyword-first tool dispatch
    │
    ├─► context.py          Relevance-scored sentence selection + cross-section dedup
    ├─► draft_refine.py     Silent draft → coverage gate → stream or refine
    ├─► brain.py            LLM call: streamed answer (routes to MODEL_DEEP for complex)
    │
    ├─► critic.py           LLM: structured self-review (parallel)
    ├─► confidence.py       LLM: 3-axis score (parallel)
    ├─► reflection.py       LLM: memory-optimised summary (parallel)
    ├─► retry.py            Conditional re-answer targeting weakest axis
    │
    ├─► world_model.py      Zero-LLM: persistent domain state (entities/facts/constraints)
    ├─► sparse.py           Zero-LLM: learns which modules help per category
    │
    └─► async_writer.py     Fire-and-forget: session, vector, KG, world model, log
```
### Fast path (arithmetic / time / KG definition)
```
Input → fast_path.try_fast_answer() → answer returned, zero LLM calls
```

### Simple / General
```
Input → classify → budget → session_ctx → answer (streamed) → async writes
LLM calls: 1
```

### Medium / Science (with reasoning gate)
```
Input → classify → budget → prefetch∥ → reason? → answer → confidence → retry?
LLM calls: 2–4
```

### Deep / Engineering / Coding
```
Input → classify → budget → prefetch∥ → reason → plan → exec_loop (early-exit)
      → tools? → context → answer → critic∥ + confidence + reflect∥ → retry?
      → async writes
LLM calls: 4–9 (exec loop steps can early-exit)
```

---

## Module Reference

### core/

#### `core/brain.py`
The inference engine. Every LLM call in the system goes through here.

**Key functions:**
- `think_fast(prompt, level)` — streamed call, user-visible output. Routes to `MODEL_DEEP` for `complex`-level tasks if a distinct model is configured in `settings.py`. Falls back to `MODEL_FAST` if they are the same (current default). Solves R4.
- `think_silent(prompt, level)` — non-streamed, all internal sub-calls. Always uses `MODEL_FAST` — sub-calls are cheap by design.
- `cache_stats()` — returns hit counts and tokens saved

**Caching layers:**
1. **Exact cache** — SHA-256 of whitespace-normalised prompt. O(1) lookup. Silent calls only.
2. **Semantic cache** — cosine similarity on `all-MiniLM-L6-v2` embeddings. Catches near-identical prompts like "explain X" vs "what is X". Threshold: 0.92. Max 512 entries (FIFO eviction).

**Adaptive KV context:** `_adaptive_ctx()` computes `num_ctx` from actual prompt length + output budget. Smaller window = faster per-token KV fill. Clamped to tier ceiling in `NUM_CTX`.

**Why streamed calls are never cached:** The final answer prompt contains dynamic context (session history, exec trace) that changes every turn. Caching it would suppress the streaming loop, producing no visible output.

---

#### `core/cli.py`
Terminal UI layer. No external dependencies — pure ANSI.

**Key exports:**
- `phase(label)` — prints a phase header with ms elapsed since last phase
- `phase_done(detail)` — prints detail line under current phase
- `Spinner` — context manager for non-blocking spinner during silent LLM calls
- `answer_header()` — prints response separator
- `answer_footer(...)` — stats dashboard: category, level, budget, turn time, cache hits, LLM call count
- `divider()` — separator between turns
- `BANNER` — startup banner
- Color helpers: `bold`, `dim`, `cyan`, `green`, `yellow`, `red`, `grey`

ANSI codes are auto-disabled when stdout is not a TTY (piped output stays clean).

---

### cognition/

#### `cognition/router.py`
Zero-LLM task classifier. Uses a regex keyword table to classify questions into 5 categories without any model call.

**Categories:** `engineering`, `coding`, `science`, `creative`, `general`

**Key design:**
- Language names (`python`, `java`) only match in programming context — prevents "who invented python" routing to coding
- Science patterns use specific vocabulary (`photosynthesis`, `DNA`) not just domain labels
- `@lru_cache(maxsize=512)` — identical questions are classified instantly
- LLM fallback only fires for ambiguous questions >6 words with no keyword match (~10% of inputs)

---

#### `cognition/scheduler.py`
Picks which cognitive modules activate based on category.

**Profiles:**
| Category | Mode | Memory | Reasoning | Critic |
|---|---|---|---|---|
| engineering | deep | ✓ | ✓ | ✓ |
| coding | deep | ✓ | ✓ | ✓ |
| science | medium | ✓ | ✓* | ✗ |
| creative | medium | ✗ | ✗ | ✗ |
| general | fast | ✗ | ✗ | ✗ |

**Reasoning gate (`_needs_reasoning`):** Checks whether a question actually needs multi-step analysis before firing the reasoner. `_REASON_YES` patterns take priority (checked first). `_REASON_NO` catches simple factual lookups. Word count heuristic (≤6 words = no reasoning) as fallback. This saves 1 LLM call on every simple science/coding question.

---

#### `cognition/token_budget.py`
Maps scheduler output to a compute budget, then refines it with adaptive estimation.

**`decide(schedule_plan, question, plan_text)`:**
1. Maps `fast/medium/deep` → `simple/medium/complex`
2. Calls `output_budget.estimate()` to predict how many tokens the answer actually needs
3. If `plan_text` is provided, uses `estimate_from_plan()` (step count × 80 tokens)
4. Returns a budget dict with `level`, `max_tokens`, `reasoning`, `memory`, `critic` flags

---

#### `cognition/output_budget.py`
Estimates output token count before generation. Solves token waste.

**`estimate(question, level, category)`:** Scores the question against signal detectors:
- `_SHORT_SIGNALS` → cap at 80 tokens (factual one-liners)
- `_MATH_SIGNALS` → cap at 120 tokens
- `_CODE_SIGNALS` → multiply by 2.5 (code blocks are token-dense)
- `_LIST_SIGNALS` → multiply by 1.8
- Category adjustments: creative +40%, coding/engineering +60%
- Hard floor: 40 tokens. Hard ceiling: tier max.

**`estimate_from_plan(plan_text, level)`:** Counts numbered steps, multiplies by 80. More steps = more synthesis needed.

---

#### `cognition/prefetch.py`
Pre-retrieval layer. Fixes the "retrieval happens after reasoning starts" problem.

**`prefetch(question, plan, budget, memory, kg, session, kg_keywords_fn)`:**
- For fast/simple mode: only session context (cheap, no embedding)
- For memory-enabled modes: fires vector recall + KG query + session build **concurrently** in a `ThreadPoolExecutor(max_workers=3)`
- Returns `PreFetchResult(knowledge, kg_context, session_ctx, fetched)`
- All context is ready before the first LLM call fires

---

#### `cognition/fast_path.py`
Zero-LLM answer paths. Runs before the entire pipeline.

**`try_fast_answer(question, kg)`:** Tries in order:
1. `_try_arithmetic()` — regex-extracts math expression, evaluates with `eval()` against whitelisted `math` functions. Guards: `=` in question = skip, division by zero = error string, infinity = None
2. `_try_time()` — matches time/date request patterns, returns `datetime.now()` formatted
3. `_try_kg()` — matches definition patterns (`what is X`), queries KG for the concept, returns subgraph if it has ≥2 lines

Returns `None` if no fast path applies → full pipeline runs.

---



---

#### `cognition/symbolic.py`
Hybrid symbolic solver layer. Tier 3 implementation. Solves P11 (Hybrid Symbolic+Neural) and P9 (Monolithic Models).

Called from `fast_path.try_fast_answer()` before any LLM path. Returns `(answer, solver_name)` or `None`.

**Solvers (tried in order):**
1. **Safe AST evaluator** — replaces the old `eval()`-based fast_path. Uses `ast.parse()` + a whitelist of safe ops/functions. Handles `^` → `**`, `×` → `*`, `÷` → `/`. Guards: division by zero, exponent > 1000, infinity/NaN → None.
2. **Linear equation solver** — handles single-variable equations: `x + 3 = 7`, `2x = 10`, `4 + x = 9`, etc. Regex pattern matching against common forms.
3. **Unit conversion** — 40+ unit pairs across length, mass, speed, data, temperature, time. Temperature handled as special cases (C↔F↔K). Normalises aliases (`kilometer` → `km`, etc.).
4. **Date arithmetic** — calculates days between two dates. Parses multiple date formats; defaults to current year if no year supplied.
5. **Constraint checker** — packing/capacity checks: `can 3 items of size 4 fit in a bag of size 10?` → `No — 3×4 = 12, capacity = 10 (120% used)`.
6. **Boolean expression evaluator** — evaluates `true AND false OR true` style expressions using AST (not `eval()`). Supports `AND`, `OR`, `NOT`, `XOR`.

**`try_symbolic(question)`** — main entry point. Returns `(answer: str, solver_name: str)` or `None`.
**`safe_eval(expr)`** — safe float evaluator, exported for use in `tool_router._calculator`.

---

#### `cognition/draft_refine.py`
Draft-then-refine for complex questions. Solves R9b. Only fires for `complex` level with no existing exec trace.

**Algorithm:**
1. Generates a short silent draft (~160 tokens, `internal` level) from a compressed prompt.
2. Scores draft coverage using the same heuristic as `executor_loop._coverage_score()` (zero LLM).
3. Three paths:
   - **`draft_direct`** (coverage ≥ 0.75): draft is sufficient. Stream it directly via a short formatting call. Saves the full 1800-token streaming call.
   - **`draft_prefix`** (coverage ≥ 0.50): draft is partially useful. Prepends it to the full prompt so the streaming call continues from the draft rather than from scratch.
   - **`full`** (coverage < 0.50 or level ≠ complex or exec trace exists): draft discarded, full streaming call as normal.

**`draft_then_refine(question, context, full_prompt, level, exec_trace)`** — main entry. Returns `(answer, mode)`.
**`should_draft(level, exec_trace)`** — quick gate predicate.

Why compute is saved: Case (a) replaces a ~1800-token streamed call with a ~160-token silent call (~11× reduction). Case (b) reduces token waste in the streaming call. Case (c) wastes only ~160 tokens (same cost as one critic/reasoner call).

---

#### `cognition/request_queue.py`
Priority request queue. Solves R5 / the idle CPU + static pipeline problems for concurrent API usage.

**Priority levels (lower = runs first):**
| Level | Value | Signal |
|---|---|---|
| FAST | 0 | Arithmetic, time queries, short definitions |
| SIMPLE | 1 | General/creative, ≤4 words |
| MEDIUM | 2 | Science/explanation patterns |
| DEEP | 3 | Engineering/coding, design/implement patterns |

**`estimate_priority(question)`** — zero LLM, O(1) regex scan. Used to assign priority before any processing.

**`RequestQueue(passthrough=True)`:**
- `passthrough=True` (CLI default) — zero overhead, calls `fn` directly, no thread overhead.
- `passthrough=False` (API default) — thread-safe priority heap with worker pool (2 workers by default).

**Starvation prevention:** entries waiting > `MAX_WAIT_S` (10s) get promoted one priority level per wait period. Deep tasks can't starve forever.

**`submit(fn, *args, question, priority)`** — enqueue or passthrough.
**`submit_and_wait(..., timeout)`** — blocking version, used by the API server.
**`stats()`** — returns queue depth, submitted/completed counts by priority, promotion count, avg wait ms.

Persisted: no persistence — in-process only. Monitored via `GET /queue/stats` and `queue stats` CLI command.


#### `cognition/reasoner.py`
Structured task decomposition before answering.

**Prompt structure (5 points):**
1. Core question (one sentence)
2. Sub-problems (bullet list, max 4)
3. Key facts/knowledge needed
4. Likely failure modes or edge cases
5. Best approach (one sentence)

Output is passed to `planner.py` so plan steps are grounded in the decomposition.

---

#### `cognition/planner.py`
Breaks a goal into a numbered execution plan. Receives reasoner output to avoid redundant analysis.

**Prompt:** Max 5 steps, each concrete and actionable, with biggest risk in parentheses. If `reasoning` is provided, it's prepended to the prompt.

---

#### `cognition/executor_loop.py`
Executes a multi-step plan with early-exit. Solves "system doesn't know when to stop thinking."

**`run_execution_loop(goal, plan_text)`:**
- Skips if plan has <2 steps
- Each step: `_execute_step()` fires `think_silent()`, detects `TOOL:` calls, dispatches or returns LLM output
- Retry once on step failure
- `_should_replan()` fires on failure if steps remain
- **Early-exit:** After each step, `_coverage_score()` checks keyword overlap between goal and accumulated trace. If coverage ≥ 0.65, loop exits early.

**Coverage score (zero LLM):** keyword overlap − unresolved marker penalty + concrete output bonus. Unresolved markers: `todo`, `unclear`, `need to`, etc. Concrete patterns: numbers, code blocks, `result:`, `conclusion:`, etc.

---

#### `cognition/critic.py`
Structured self-review against 5 specific failure dimensions a 1.5B model is prone to:
1. Factual errors or unsupported claims
2. Missing critical information
3. Overly confident statements
4. Logical inconsistencies
5. Assumptions presented as facts

Returns `[ISSUE] description` lines or `[OK]`. Structured output is parsed by `retry.py`.

---

#### `cognition/confidence.py`
3-axis answer scoring: `factual`, `complete`, `clear` (each 0–100). Takes critic output as context to avoid re-reading the answer blind.

**Output format:** `confidence: <avg> | factual: <n> | complete: <n> | clear: <n> | issues: <one line>`

---

#### `cognition/reflection.py`
Creates a memory-optimised dense summary of the Q&A turn. Output is stored to vector memory — designed to be useful when recalled, not just a journal entry.

**Prompt:** topic, key facts established, corrections needed, lesson learned. One dense paragraph, no filler.

---

#### `cognition/retry.py`
Confidence-gated retry. One retry maximum. Never retries simple/fast tasks.

**`maybe_retry()`:**
1. Parses aggregate confidence score
2. If ≥ threshold (55): returns original answer
3. Identifies weakest axis from `factual/complete/clear` scores
4. Builds retry prompt targeting that specific dimension + `[ISSUE]` lines from critic
5. Calls `think_fast()` again

**`_parse_confidence()`** — extracts numeric score from structured confidence output.
**`_parse_weakest_axis()`** — finds lowest-scoring axis to target.

---

#### `cognition/world_model.py`
Persistent domain state model. Tier 3 implementation. Solves R12 / the "starts from zero" problem at the domain level.

**What it tracks:**
- **Entities** — named things the user is working with, with status (`mentioned`, `designing`, `decided`, `complete`) and notes
- **Facts** — established truths from this session's answers
- **Constraints** — limits/requirements mentioned by user
- **Domain** — inferred topic area (e.g. "distributed systems")

**`WorldModelManager.get_context()`** — returns a compact `[World Model]` block injected into prompts before answering. Returns empty string when model is empty (no overhead on fresh sessions).

**`WorldModelManager.update(question, answer, category)`** — extracts world model updates after each turn via a single internal LLM call. Only runs for `engineering/coding/science` categories (general/creative don't build domain state). Fired async via `async_writer.py`.

**`WorldModelManager.reset()`** — clears the model (new project/domain).

Hard caps: 20 entities, 30 facts, 15 constraints — keeps context injection lean.
Persisted to `data/world_model.json`.

---

#### `cognition/adaptive_depth.py`
Learns the minimum execution depth needed per (category, complexity bucket). Tier 3 implementation. Solves R14 / R10 at the execution level.

**Complexity buckets (zero LLM):**
- `simple` — ≤8 words
- `multi` — multi-part signal patterns (`compare`, `also`, `list all ways`)
- `medium` — ≤15 words
- `complex` — everything else

**`AdaptiveDepth.recommend(category, question)`** — returns recommended `max_steps` for the executor loop. After `MIN_OBS=3` observations, caps steps at `avg_steps_historically_used + 1`. Falls back to `MAX_STEPS=5` while learning.

**`AdaptiveDepth.should_skip_plan(category, question)`** — returns `True` if this bucket historically gets good confidence without a plan at all (avg steps < 1.5, conf ≥ 68, no retries). Skips the entire plan→exec pipeline.

**`AdaptiveDepth.record(category, question, steps_used, confidence, retried)`** — records outcome for EMA update.

Persisted to `data/adaptive_depth.json`.

---

#### `cognition/context.py`
Priority-ranked deterministic context assembly with cross-section deduplication. Zero LLM calls. Replaces the old LLM compression approach. Solves R6 (context window waste) and R7 (context dedup).

**Algorithm:**
1. Tokenise question into content words (stop-word filtered).
2. For each section, split into sentences, score by term overlap with question tokens (normalised by geometric mean of lengths).
3. Greedily select highest-scoring sentences that fit within the section's char budget, restoring original sentence order.
4. **Cross-section deduplication** — before final assembly, remove sentences from lower-priority sections that have Jaccard similarity ≥ 0.6 with any already-selected sentence. Handles the common case where vector memory, KG context, and session all repeat the same fact.
5. Hard cap at `MAX_CONTEXT_CHARS` (2000), cutting at last newline.

**Priority order (highest → lowest):**
1. ANALYSIS (reasoning output) — 600 chars
2. PLAN — 300 chars
3. MEMORY (vector recall) — 400 chars
4. SESSION — 300 chars

**Why this matters:** Every character costs KV-cache entries. Relevance scoring + dedup ensures those entries are spent on sentences most likely to affect the answer, not whatever happened to come first in the vector recall results.


---

#### `cognition/sparse.py`
Learns which modules actually improve answers per category and disables ones that don't.

**Algorithm:** Per (category, module), maintains EMA of confidence when module was ON vs OFF. If `on_conf − off_conf < −0.02` (module hurts), marks it skippable. Requires `MIN_OBS=2` observations in each state before skipping.

**Tracked modules:** reasoning, memory, critic, plan, reflection, tools

**`override(plan)`** — applies learned skips to a scheduler plan before execution.
**`report()`** — returns delta, skip status, and observation counts per (category, module).

Persisted to `data/sparse_stats.json`.

---

### memory/

#### `memory/vector_memory.py`
Persistent semantic memory via ChromaDB + `all-MiniLM-L6-v2` embeddings.

**`remember(text)`** — stores with UUID (no collision). Encoder loaded once at init.
**`recall(query, k=3)`** — cosine similarity search. Guards against empty collection.

Data persisted to `data/vector_db/` (ChromaDB SQLite + HNSW index).

---

#### `memory/knowledge_graph.py`
Structured concept graph extracted from answers.

**Storage:** `data/knowledge_graph.json` — nodes + edges with relation labels.
**`learn(text)`** — skips if `len(text) < 120` (not worth extraction). Calls `_extract_triples()` → LLM extracts up to 8 `subject | relation | object` triples. Deduplicates before adding.
**`query(concept, depth=2)`** — fuzzy node match, BFS 2 hops in both directions, returns readable triple lines.

---

#### `memory/session.py`
Rolling in-session conversation memory. No cross-session persistence.

**Compression:** When raw history exceeds 2500 chars, `_extractive_summary()` runs in a background thread — **zero LLM call**. TF-IDF sentence scoring: builds term-frequency table, scores sentences by avg TF of content words, keeps top 6 by score in original order.

**`build()`** — returns `[Summary] + [Recent N turns]`, all thread-safe via `threading.Lock`.
**`add_turn()`** — appends and fires background compression if needed. Never blocks caller.

---

#### `memory/consolidation.py`
Background memory sleep cycle. Runs every 5 minutes when idle, or on demand.

**Pass 1 — Deduplication:** Embeds all memories, finds pairs with cosine similarity ≥ 0.92, merges them via LLM (`_merge_memories()`), deletes originals. Each entry merged at most once per pass.

**Pass 2 — Pruning:** Deletes entries with `confidence: 0–5` markers (low-quality stored answers).

Minimum 10 entries before running. Tracks `merges`, `prunes`, `runs` stats.

---

#### `memory/async_writer.py`
Fire-and-forget background write queue. Solves "post-turn writes blocking the return path."

**`submit(fn, *args)`** — wraps in `_safe_run`, submits to persistent `ThreadPoolExecutor(max_workers=3)`. Errors print but never crash the REPL. Pruning of completed futures runs on each submit.

**`flush(timeout=5.0)`** — called at shutdown via `atexit`, waits for pending writes.

---

#### `memory/identity.py`
Per-session UUID with metadata tracking: turn count, categories, confidence scores, topics.

**`record_turn(category, confidence, topic)`** — appends to in-memory lists.
**`save()`** — appends session summary as JSON line to `data/sessions.json`.
**`load_recent(limit=5)` / `print_history()`** — reads JSONL, shows past sessions at startup.

---

#### `memory/json_memory.py`
Append-only JSONL conversation log. O(1) write.

**`save(entry)`** — appends `{...entry, ts: ISO8601}` as one JSON line to `logs/session_log.jsonl`.
**`get_recent(limit=10)`** — reads tail of log file.

---

### tools/

#### `tools/tool_router.py`
Tool dispatch engine with keyword pre-filter.

**Tools:** `calculator`, `python`, `memory`, `knowledge`, `time`

**`run_tools_if_needed(task, context, plan_mode)`:**
1. `fast` or `creative` mode → return immediately, no check
2. `_keyword_tool_check()` — regex scan for obvious tool needs (time request, math expression) → dispatch without LLM
3. LLM tool-decision only if keywords don't match

**`_parse_tool_calls(text)`** — extracts `TOOL: name | input` lines from LLM output.
**`_dispatch(calls)`** — routes to tool functions, returns formatted results.

Memory refs injected by `_set_memory_refs(vm, kg)` called from `main.py`.

---

#### `tools/executor.py`
Safe Python code execution in a subprocess.

**`run_python(code, timeout=10)`** — runs `python3 -c <code>`, captures stdout/stderr, returns `{stdout, stderr, ok}`. Timeout: 10s.

---

#### `tools/goal_tracker.py`
Simple dataclass-based goal/step tracker. Not yet wired into the main loop — available for future use.

**`Goal(description)`** → `add_step(task)` → `finish_step(index)` → `progress()` string.

---

### api/

#### `api/server.py`
FastAPI streaming REST interface.

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness + cache stats + world model stats |
| POST | `/chat` | Full cognitive loop, SSE streaming (v0.8: full feature parity with main.py) |
| POST | `/chat/simple` | Direct LLM, no pipeline |
| GET | `/memory` | Recent log entries |
| GET | `/graph/stats` | KG node/edge counts |
| GET | `/graph/query?concept=X` | KG subgraph query |
| GET | `/session` | Current session summary |
| DELETE | `/session` | Clear session memory |
| POST | `/memory/sleep` | Trigger consolidation manually |
| GET | `/sparse/report` | Sparse activation stats |
| GET | `/identity/history` | Past session summaries |
| GET | `/world/model` | Current world model (entities, facts, constraints) |
| DELETE | `/world/model` | Reset world model (new project/domain) |
| GET | `/depth/report` | Adaptive depth stats per (category, complexity) |
| GET | `/monitor` | All stats as JSON (same as `python monitor.py --json`) |

**Note (v0.8):** The API server now has full feature parity with `main.py`. All features — fast_path, prefetch, sparse activation, confidence-gated retry, world model, adaptive depth, and async writes — are active in the `/chat` endpoint.

---

---

### monitor.py

Standalone stats dashboard. No inference required — reads data files directly.

**Usage:**
```bash
python monitor.py              # single snapshot
python monitor.py --watch      # refresh every 3s (Ctrl+C to stop)
python monitor.py --json       # JSON output for scripts / dashboards


### config/

#### `config/settings.py`
All tunable constants in one place.

See [Configuration Reference](#configuration-reference) section below.

---

## Research Problems Addressed

| Problem | What it is | Solution in codebase |
|---|---|---|
| P1 Models overqualified | LLM used for tasks that need no reasoning | `fast_path.py` (zero LLM), `scheduler._needs_reasoning()` gate |
| P2 Starts from zero | Same context recomputed every turn | `vector_memory.py` + `session.py` + semantic cache in `brain.py` |
| P3 Token waste | Static max_tokens regardless of question | `output_budget.py` estimates before generation; `token_budget.decide()` |
| P4 Retrieval too late | Memory fetched after reasoning starts | `prefetch.py` fires all retrieval in parallel before first LLM call |
| P5 Hardware as infinite | Post-turn writes block the response path | `async_writer.py` — all writes fire-and-forget |
| P6 Same pipeline for all | Every question goes through full pipeline | Category-aware routing: 5 profiles × reasoning gate × sparse activation |
| P7 Doesn't stop thinking | Unnecessary plan steps execute regardless | `executor_loop.py` early-exit via coverage heuristic |
| P8 Repeated requests | Near-identical questions recomputed | Semantic response cache in `brain.py` (cosine ≥ 0.92) |
| P9 Monolithic model | One model path for everything | `fast_path.py`: arithmetic, time, KG definition — zero inference |
| R2 KV cache explosion | Fixed large context window allocated always | `brain._adaptive_ctx()` sizes to actual prompt + output |
| R3 Repeated prompt work | Same internal prompts recomputed | Exact SHA-256 cache + semantic cache in `brain.py` |
| R5 Static inference | Same modules always active | `sparse.py` learns per-category module effectiveness, disables duds |
| R7 Context window waste | All context injected raw into prompt | `context.py` priority-ranked truncation, 2000 char total budget |
| R9 One token at a time | Session compression used full LLM call | `session._extractive_summary()` — TF-IDF, pure Python, zero LLM |
| R10 Reasoning overkill | Reasoner fires on simple factual questions | `scheduler._needs_reasoning()` regex gate |
| R11 KV fragmentation | Fixed context window per tier | `_adaptive_ctx()` fits window to actual prompt + budget |
| R4 Most prompts don't need huge model | One model for all task complexity | `brain.think_fast()` routes to `MODEL_DEEP` for complex-level tasks |
| R12 World model | No memory of current domain state | `world_model.py` — entities, facts, constraints persisted across turns |
| R14 Adaptive reasoning depth | Fixed MAX_STEPS regardless of question | `adaptive_depth.py` — learns min steps per (category, complexity) |

---

## Call Count by Mode

| Mode | Category | Min LLM calls | Max LLM calls |
|---|---|---|---|
| fast_path | any | 0 | 0 |
| fast | general | 1 | 1 |
| medium (no reason gate) | science/creative | 2 | 4 |
| medium (with reason) | science | 3 | 5 |
| deep | engineering/coding | 4 | 9 |

Deep mode breakdown (max): reason(1) + plan(1) + exec steps(1–5, early-exit) + answer(1) + critic(1) + confidence(1) + reflect(1) = 7–11, but critic/confidence/reflect run in parallel so wall-clock is lower.

---

## Data Files

| Path | Format | Contents |
|---|---|---|
| `data/vector_db/` | ChromaDB | Persistent vector memory (embeddings + documents) |
| `data/knowledge_graph.json` | JSON | Directed concept graph (nodes + edges) |
| `data/sessions.json` | JSONL | Session identity history (one JSON per line) |
| `data/sparse_stats.json` | JSON | Sparse activation EMA stats per (category, module) |
| `data/adaptive_depth.json` | JSON | Adaptive depth EMA stats per (category, complexity_bucket) |
| `data/world_model.json` | JSON | Persistent world model (entities, facts, constraints, domain) |
| `logs/session_log.jsonl` | JSONL | Per-turn log: question, category, retry flag, timestamp |

---

## CLI Commands

Run with: `python main.py` or `aeromind` (if installed via pyproject.toml)

| Input | Effect |
|---|---|
| Any question | Full cognitive loop |
| `help` | Show available commands |
| `sparse report` | Print learned module effectiveness as JSON |
| `depth report` | Print adaptive depth stats per category as JSON |
| `world model` | Print current world model (entities, facts, constraints) |
| `world reset` | Clear world model (start fresh domain) |
| `sleep now` | Run memory consolidation immediately |
| `cache stats` | Print exact + semantic cache hit rates as JSON |
| `exit` / `quit` / `q` | Shutdown (flushes async writes first) |

---

## API Endpoints

Start: `uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload`

**POST /chat** — full pipeline with SSE streaming
```json
{ "message": "explain binary search", "stream": true }
```
SSE events: `{"type": "status"|"token"|"done"|"meta"|"error", "content": ...}`

**GET /health**
```json
{ "status": "ok", "model": "qwen2.5:1.5b", "calls": 12, "exact_hits": 3, "sem_hits": 1 }
```

**GET /graph/query?concept=tcp**
```json
{ "concept": "tcp", "subgraph": "tcp → [uses] → three-way handshake\n..." }
```

---

## Configuration Reference

All settings in `config/settings.py`:

| Setting | Default | Effect |
|---|---|---|
| `MODEL_FAST` | `qwen2.5:1.5b` | Model for all calls |
| `NUM_THREADS` | `4` | Ollama CPU threads |
| `KEEP_ALIVE` | `60m` | Model stays in RAM between calls |
| `NUM_PREDICT.internal` | `160` | Max tokens for silent sub-calls |
| `NUM_PREDICT.simple` | `250` | Max tokens for fast/general answers |
| `NUM_PREDICT.medium` | `700` | Max tokens for science/creative |
| `NUM_PREDICT.complex` | `1800` | Max tokens for engineering/coding |
| `NUM_CTX.*` | 512–4096 | KV-cache ceiling per level (adaptive sizing uses less) |
| `SEMANTIC_CACHE_THRESHOLD` | `0.92` | Cosine similarity for cache hit |
| `SEMANTIC_CACHE_MAX_ENTRIES` | `512` | FIFO eviction after this many entries |
| `MAX_CONTEXT_CHARS` | `2000` | Total chars across all context sections |
| `CONFIDENCE_RETRY_THRESHOLD` | `55` | Retry if confidence score < this |
| `OUTPUT_BUDGET_MIN` | `40` | Floor for adaptive token estimation |
| `MEMORY_RECALL_K` | `3` | Vector memory results per query |
| `KG_EXTRACT_MAX_CHARS` | `800` | Text fed to KG triple extraction |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Embedding model for memory + semantic cache |

---

## Dependencies

**Runtime** (from `requirements.txt`):
- `ollama` — local LLM inference via Ollama API
- `chromadb` — persistent vector database
- `sentence-transformers` — embeddings for memory and semantic cache
- `networkx` — knowledge graph (DiGraph)
- `numpy` — cosine similarity for semantic cache
- `fastapi` + `uvicorn` — REST API
- `pydantic` — request/response models

**Dev** (from `requirements-dev.txt`):
- `pytest` + `pytest-asyncio` + `pytest-cov`
- `ruff` — linting

Python 3.11+ required (uses `X | Y` union types, `match` statements not used but planned).
