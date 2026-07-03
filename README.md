# AeroMind

> A local cognitive AI architecture. Intelligence through design, not scale.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://python.org)
[![Model](https://img.shields.io/badge/Model-Qwen2.5%201.5B-green)](https://ollama.com/library/qwen2.5)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)]()

---

## The Question

Modern AI advances by scaling — more parameters, more GPUs, more electricity.

AeroMind asks a different question:

> **Can a small local model become significantly more capable through architecture rather than scale?**

Airplanes were not invented by making larger hot air balloons.

AeroMind treats the language model as one component inside a larger cognitive system — not the entire intelligence. Every design decision exists to reduce wasted compute while preserving answer quality.

---

## Quick Start

**Docker (recommended — works anywhere):**
```bash
git clone https://github.com/your-username/AeroMind.git
cd AeroMind
docker compose up -d

# First run downloads the model (~1GB). Then:
curl http://localhost:8000/health
```

**Local (Python + Ollama):**
```bash
git clone https://github.com/your-username/AeroMind.git
cd AeroMind
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:1.5b
python main.py
```

See [DEPLOY.md](DEPLOY.md) for GPU cloud deployment (RunPod, AWS, GCP).

---

## What it does

AeroMind wraps a 1.5B parameter model in a multi-stage cognitive pipeline. The pipeline only activates the modules a task actually needs — a simple factual question costs 1 LLM call; a complex engineering question costs 4–9.

```
User Input
    │
    ├─► fast_path.py      Zero-LLM: arithmetic, time, KG lookup → answer immediately
    │
    ├─► router.py         Zero-LLM: keyword classifier → category (5 types)
    ├─► scheduler.py      Picks which modules activate + reasoning gate
    ├─► sparse.py         Disables modules history shows don't help per category
    ├─► token_budget.py   Estimates output tokens before generation
    │
    ├─► prefetch.py       Parallel: vector recall + KG + session (before any LLM call)
    │
    ├─► reasoner.py       LLM: structured task decomposition (gated)
    ├─► planner.py        LLM: numbered execution plan
    ├─► executor_loop.py  LLM: step-by-step execution with early-exit
    ├─► draft_refine.py   Silent draft → coverage gate → stream or refine
    │
    ├─► context.py        Relevance-scored sentence selection + cross-section dedup
    ├─► brain.py          LLM: streamed answer
    │
    ├─► critic.py         LLM: structured self-review (parallel)
    ├─► confidence.py     LLM: 3-axis score (parallel)
    ├─► reflection.py     LLM: memory-optimised summary (parallel)
    ├─► retry.py          Conditional re-answer targeting weakest axis
    │
    └─► async_writer.py   Fire-and-forget: session, vector, KG, world model, log
```

---

## What each optimisation saves

| Optimisation | What it avoids | Applies to |
|---|---|---|
| Fast path (arithmetic/time/KG) | 100% of inference tokens | ~25% of queries |
| Adaptive output budget | 40–80% of output tokens | ~70% of queries |
| Early-exit execution loop | 1–3 LLM calls per deep query | ~60% of deep queries |
| Reasoning gate | 1 LLM call on simple lookups | ~50% of science/engineering |
| Semantic + exact cache | 100% for repeated questions | Grows with usage |
| Sparse activation | 1–2 modules per learned category | After ~10 turns |
| Draft-then-refine | ~89% of output tokens when draft is sufficient | ~30% of deep queries |
| Adaptive depth | 1–4 exec steps per learned bucket | ~40% of deep queries |
| Session TF-IDF compression | 1 LLM call per compression cycle | Every ~2500 chars of history |
| KV prefix pinning | System prompt re-computation | Every single call |

---

## Cost compared to cloud AI

Running a mixed workload (25% fast-path, 30% general, 20% science, 25% coding/engineering):

| Setup | $/query | $/1M queries |
|---|---|---|
| **AeroMind on CPU (current)** | ~$0.000002 | ~$2 |
| AeroMind on RTX 4090, 7B model | ~$0.000031 | ~$31 |
| AeroMind on H100, 7B model | ~$0.000054 | ~$54 |
| Naive same hardware (no pipeline) | ~$0.000480 | ~$480 |
| GPT-4o mini | ~$0.000225 | ~$225 |
| GPT-4o | ~$0.007000 | ~$7,000 |

The pipeline optimisations save ~52% of inference cost **regardless of hardware**. See `benchmarks/` for full numbers.

---

## Architecture overview

**5 pipeline modes, chosen per query:**

| Category | Mode | LLM calls | Memory | Reasoning | Critic |
|---|---|---|---|---|---|
| fast_path | instant | 0 | — | — | — |
| general | fast | 1 | ✗ | ✗ | ✗ |
| science | medium | 2–4 | ✓ | gated | ✗ |
| creative | medium | 2–3 | ✗ | ✗ | ✗ |
| coding / engineering | deep | 4–9 | ✓ | ✓ | ✓ |

**Memory system (3 layers):**
- **Vector memory** — ChromaDB + `all-MiniLM-L6-v2` embeddings. Recalled semantically on every turn.
- **Knowledge graph** — networkx DiGraph. LLM extracts `(subject, relation, object)` triples from every answer.
- **World model** — persistent domain state: entities, facts, constraints, domain label. Injected into prompts for multi-turn engineering/coding sessions.

**Self-improvement without retraining:**
- `sparse.py` — EMA-tracks which modules improve confidence per category. Disables ones that don't.
- `adaptive_depth.py` — learns minimum execution steps per (category, complexity). Stops wasting budget.
- `consolidation.py` — background sleep cycle merges near-duplicate memories (cosine ≥ 0.92) and prunes low-quality ones.

---

## Project structure

```
AeroMind/
├── main.py                     # CLI REPL — full cognitive loop
├── monitor.py                  # Live stats dashboard
├── Dockerfile                  # Container definition
├── docker-compose.yml          # Ollama + AeroMind orchestration
├── DEPLOY.md                   # Deployment guide (local + GPU cloud)
│
├── api/server.py               # FastAPI + SSE streaming REST API
│
├── cognition/
│   ├── router.py               # Zero-LLM keyword classifier
│   ├── scheduler.py            # Module activation + reasoning gate
│   ├── token_budget.py         # Compute allocation
│   ├── output_budget.py        # Adaptive token estimation
│   ├── prefetch.py             # Parallel pre-retrieval
│   ├── fast_path.py            # Zero-LLM answer paths
│   ├── symbolic.py             # AST solver: arithmetic, units, equations, dates
│   ├── reasoner.py             # Structured task decomposition
│   ├── planner.py              # Execution plan builder
│   ├── executor_loop.py        # Plan runner with early-exit
│   ├── draft_refine.py         # Draft-then-refine (speculative)
│   ├── context.py              # Relevance-scored context assembly
│   ├── critic.py               # Structured self-review
│   ├── confidence.py           # 3-axis answer scoring
│   ├── reflection.py           # Memory-optimised summary
│   ├── retry.py                # Confidence-gated retry
│   ├── sparse.py               # Learned sparse activation
│   ├── adaptive_depth.py       # Adaptive reasoning depth
│   ├── world_model.py          # Persistent domain state
│   └── request_queue.py        # Priority request queue
│
├── memory/
│   ├── vector_memory.py        # ChromaDB semantic memory
│   ├── knowledge_graph.py      # networkx concept graph
│   ├── session.py              # Rolling TF-IDF compressed history
│   ├── consolidation.py        # Background dedup + prune
│   ├── async_writer.py         # Fire-and-forget write queue
│   ├── identity.py             # Session UUID + history
│   └── json_memory.py          # Append-only JSONL log
│
├── tools/
│   ├── tool_router.py          # Tool dispatch (calculator, python, memory, KG, time)
│   ├── executor.py             # Python subprocess sandbox
│   └── goal_tracker.py         # Goal/step tracker
│
├── core/
│   ├── brain.py                # Inference engine (cache + adaptive ctx + model routing)
│   └── cli.py                  # Terminal UI
│
├── config/settings.py          # All tunable constants
│
├── benchmarks/
│   ├── benchmark.py            # Pipeline token/cost benchmark
│   ├── cost_analysis.py        # GPU vs CPU cost analysis
│   └── README.md
│
└── data/                       # Runtime data (persisted via Docker volumes)
    ├── vector_db/              # ChromaDB
    ├── knowledge_graph.json
    ├── sessions.json
    ├── sparse_stats.json
    ├── adaptive_depth.json
    └── world_model.json
```

---

## CLI usage

```bash
python main.py
```

Built-in commands:

| Command | Effect |
|---|---|
| Any question | Full cognitive loop |
| `sparse report` | Learned module effectiveness per category |
| `depth report` | Adaptive depth stats per category |
| `world model` | Current domain state (entities, facts, constraints) |
| `world reset` | Clear world model (new project) |
| `sleep now` | Run memory consolidation immediately |
| `cache stats` | Exact + semantic cache hit rates |
| `queue stats` | Request queue priority distribution |
| `help` | All commands |
| `exit` / `q` | Shutdown |

---

## REST API

```bash
# Docker:
docker compose up -d

# Local:
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/chat` | Full cognitive loop, SSE streaming |
| `POST` | `/chat/simple` | Direct LLM, no pipeline |
| `GET` | `/health` | Liveness + cache + world model stats |
| `GET` | `/memory` | Recent log entries |
| `GET` | `/graph/stats` | KG node/edge counts |
| `GET` | `/graph/query?concept=X` | KG subgraph query |
| `GET` | `/session` | Current session summary |
| `DELETE` | `/session` | Clear session |
| `POST` | `/memory/sleep` | Trigger consolidation |
| `GET` | `/sparse/report` | Sparse activation stats |
| `GET` | `/depth/report` | Adaptive depth stats |
| `GET` | `/world/model` | Current world model |
| `DELETE` | `/world/model` | Reset world model |
| `GET` | `/queue/stats` | Request queue stats |
| `GET` | `/identity/history` | Past session summaries |
| `GET` | `/monitor` | All stats as JSON |

**Stream a response:**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "design a rate limiter", "stream": true}' \
  --no-buffer
```

SSE events: `{"type": "status"|"token"|"done"|"meta"|"error", "content": ...}`

---

## Configuration

All constants in `config/settings.py`. Key ones:

```python
MODEL_FAST   = "qwen2.5:1.5b"   # change to 7b/14b/72b for GPU deployments
MODEL_DEEP   = "qwen2.5:1.5b"   # separate model for complex tasks (optional)
NUM_THREADS  = 4                  # set to physical CPU core count
KEEP_ALIVE   = "60m"             # keeps model in RAM — no reload overhead

NUM_PREDICT  = {"simple": 250, "medium": 700, "complex": 1800, "internal": 160}
NUM_CTX      = {"simple": 1024, "medium": 2048, "complex": 4096, "internal": 512}
NUM_KEEP     = 32                 # KV cache prefix pinning (system prompt)
USE_MMAP     = True               # memory-map weights (reduces startup time)

CONFIDENCE_RETRY_THRESHOLD = 55   # retry answer if confidence < this
SEMANTIC_CACHE_THRESHOLD   = 0.92 # cosine similarity for cache hit
```

---

## Deployment

See [DEPLOY.md](DEPLOY.md) for the full guide including:
- Local Docker setup
- GPU cloud VM (RunPod, AWS, GCP)
- Switching to 7B/14B/72B models
- Exposing the API publicly

**tl;dr for a GPU server:**
1. Uncomment the GPU block in `docker-compose.yml`
2. Change `qwen2.5:1.5b` → `qwen2.5:7b` in the same file
3. Update `MODEL_FAST` in `config/settings.py`
4. `docker compose up -d --build`

---

## Benchmarks

```bash
python benchmarks/benchmark.py          # token + cost breakdown per query type
python benchmarks/benchmark.py --cost   # cost projections at scale
python benchmarks/cost_analysis.py      # GPU vs CPU, optimised vs naive
```

---

## Research problems addressed

| Problem | Solution |
|---|---|
| Models overqualified for simple tasks | `fast_path.py` + `scheduler._needs_reasoning()` gate |
| Every request starts from zero | Vector memory + session + semantic cache |
| Token waste | `output_budget.py` estimates before generation |
| Retrieval too late | `prefetch.py` fires all retrieval in parallel before first LLM call |
| Post-turn writes blocking response | `async_writer.py` — fire-and-forget |
| Same pipeline for everything | 5 category profiles × reasoning gate × sparse activation |
| Doesn't know when to stop thinking | `executor_loop.py` early-exit via coverage heuristic |
| Repeated near-identical requests | Semantic response cache (cosine ≥ 0.92) |
| One model for all complexity | `brain.py` routes to `MODEL_DEEP` for complex tasks |
| KV cache explosion | `_adaptive_ctx()` sizes window to actual prompt + output |
| KV fragmentation | `num_keep` pins system prompt tokens — never re-encoded |
| Static inference pipeline | `sparse.py` + `adaptive_depth.py` learn per-category behaviour |
| Context window waste | `context.py` relevance scoring + Jaccard dedup |
| Weight loading overhead | `use_mmap` + `use_mlock` options in every Ollama call |
| World state forgotten each turn | `world_model.py` — entities, facts, constraints persist |

---

## Philosophy

The language model is a reasoning engine — not the entire intelligence.

AeroMind's thesis: architectural depth can substitute for parameter scale. A 1.5B model with memory, structured knowledge, symbolic solvers, reflection, and learned sparse activation should outperform a naive call to a much larger model on well-defined tasks — while running locally, consuming a fraction of the energy, at near-zero marginal cost.

This is a research prototype. Everything is experimental.

---

## Roadmap

| Version | Status | Milestone |
|---|---|---|
| v0.2 | ✅ | Restructured architecture, parallel calls, inference cache |
| v0.3 | ✅ | Knowledge graph, reflection, tool use, session memory, API |
| v0.4 | ✅ | Sparse activation, sleep cycle, execution loop, retry, identity |
| v0.5 | ✅ | World model, adaptive depth, dynamic model routing, API parity, monitor |
| v0.9 | ✅ | Symbolic solver, draft-refine, request queue, KV pinning, memory layout, Docker |
| v1.0 | 🔜 | LoRA self-fine-tuning adapter (model improves from its own usage) |

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
