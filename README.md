# AeroMind

> A lightweight experimental AI architecture that explores intelligence beyond large language models.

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

AeroMind treats the language model as one component inside a larger cognitive system — not the entire intelligence.

---

## What It Does

AeroMind wraps a 1.5B parameter local model in a multi-stage cognitive pipeline that activates only the modules a task actually needs:

```
User Input
    │
    ▼
┌─────────────────────────────────────────────────┐
│                 Cognitive Controller             │
│                                                  │
│  Router → Scheduler → Sparse Activation          │
│                 │                                │
│    ┌────────────┼────────────────┐               │
│    ▼            ▼                ▼               │
│  Memory    Knowledge Graph   Session History      │
│    │            │                │               │
│    └────────────┴────────┬───────┘               │
│                          ▼                       │
│              Planner ──► Execution Loop          │
│                          │                       │
│              Reasoner ───┘                       │
│                          │                       │
│              Tool Use ───┘                       │
│                          ▼                       │
│              Context Compression                 │
│                          │                       │
│                    Qwen 2.5 1.5B                 │
│                   (Final Answer)                 │
│                          │                       │
│    ┌─────────────────────┼─────────────────────┐ │
│    ▼                     ▼                     ▼ │
│  Critic            Confidence            Reflection│
│                          │                       │
│              Confidence-Gated Retry              │
│                          │                       │
│              Memory Consolidation                │
│           (Vector DB + Knowledge Graph)          │
└─────────────────────────────────────────────────┘
    │
    ▼
  Answer + Session Identity logged
```

---

## Architecture

| Module | File | Role |
|--------|------|------|
| **Router** | `cognition/router.py` | Classifies task type with one silent LLM call |
| **Scheduler** | `cognition/scheduler.py` | Maps category → module activation profile |
| **Sparse Activation** | `cognition/sparse.py` | Learns which modules actually help per category; disables ones that don't |
| **Token Budget** | `cognition/token_budget.py` | Derives compute limits from scheduler (no extra LLM call) |
| **Planner** | `cognition/planner.py` | Breaks goal into numbered steps |
| **Execution Loop** | `cognition/executor_loop.py` | Runs plan step-by-step with tools; re-plans on failure |
| **Reasoner** | `cognition/reasoner.py` | Pre-answer analysis pass |
| **Context Manager** | `cognition/context.py` | Assembles + compresses context; only compresses when needed |
| **Critic** | `cognition/critic.py` | Reviews generated answer for mistakes |
| **Confidence** | `cognition/confidence.py` | Scores answer reliability 0–100 |
| **Reflection** | `cognition/reflection.py` | Extracts lessons from each turn; writes to memory |
| **Retry** | `cognition/retry.py` | Auto-retries answers below confidence threshold |
| **Vector Memory** | `memory/vector_memory.py` | ChromaDB + sentence-transformers semantic memory |
| **Knowledge Graph** | `memory/knowledge_graph.py` | Concept graph extracted from answers; traversed at recall |
| **Session Memory** | `memory/session.py` | Rolling compressed conversation history |
| **Sleep Cycle** | `memory/consolidation.py` | Background dedup + prune of vector DB |
| **Session Identity** | `memory/identity.py` | UUID sessions with confidence/topic tracking across runs |
| **Tool Router** | `tools/tool_router.py` | Dispatches calculator, Python, memory, knowledge, time tools |
| **Brain** | `core/brain.py` | Ollama wrapper with cache, num_predict cap, num_ctx sizing |
| **REST API** | `api/server.py` | FastAPI + SSE streaming endpoint |

---

## Speed Design

The system is optimised to minimise wall-clock time and token cost without reducing model parameters:

- **Inference cache** — SHA-256 keyed, whitespace-normalised. Same semantic prompt = zero compute.
- **`num_predict` hard cap** — model stops at budget (256 internal / 300 simple / 2000 complex). No runaway generation.
- **`num_ctx` per level** — 512 for internal calls, 4096 for complex. Smaller KV-cache = faster tokens.
- **Planner + Reasoner parallel** — run concurrently via `ThreadPoolExecutor`.
- **Critic + Confidence + Reflection parallel** — all three post-answer calls run at the same time.
- **Sparse Activation** — after enough turns, skips modules that consistently add no value for a task category.
- **Tool check gated** — skipped entirely for `fast` mode tasks.
- **KG learning gated** — only runs when memory is enabled.
- **`keep_alive=60m`** — model stays loaded in RAM between calls.

---

## Project Structure

```
AeroMind/
│
├── main.py                    # CLI entry point — full cognitive loop
│
├── api/
│   └── server.py              # FastAPI streaming REST API
│
├── core/
│   └── brain.py               # Ollama inference wrapper + cache
│
├── cognition/
│   ├── router.py              # Task classifier
│   ├── scheduler.py           # Module activation profiles
│   ├── token_budget.py        # Compute allocation
│   ├── sparse.py              # Learned sparse activation
│   ├── planner.py             # Step planner
│   ├── executor_loop.py       # Plan execution loop
│   ├── reasoner.py            # Pre-answer reasoning
│   ├── context.py             # Context assembly + compression
│   ├── critic.py              # Self-review
│   ├── confidence.py          # Answer scoring
│   ├── reflection.py          # Post-turn lessons
│   └── retry.py               # Confidence-gated retry
│
├── memory/
│   ├── vector_memory.py       # ChromaDB semantic memory
│   ├── knowledge_graph.py     # networkx concept graph
│   ├── session.py             # Rolling session history
│   ├── consolidation.py       # Sleep cycle — dedup + prune
│   ├── identity.py            # Session identity + history
│   └── json_memory.py         # Append-only JSONL log
│
├── tools/
│   ├── tool_router.py         # Tool dispatch engine
│   ├── executor.py            # Python sandbox
│   └── goal_tracker.py        # Goal/step tracker
│
├── config/
│   └── settings.py            # All constants in one place
│
├── data/                      # Runtime data (gitignored except .gitkeep)
│   └── vector_db/
│
├── logs/                      # Session logs (gitignored except .gitkeep)
│
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── CONTRIBUTING.md
├── NEXT_FEATURES.md
└── LICENSE
```

---

## Requirements

- **Python 3.11+**
- **[Ollama](https://ollama.com)** running locally
- **Qwen2.5 1.5B** pulled: `ollama pull qwen2.5:1.5b`
- ~4 GB RAM (model stays loaded between calls)
- Works on CPU — no GPU required

---

## Installation

```bash
# 1. Clone
git clone https://github.com/your-username/AeroMind.git
cd AeroMind

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull the model (Ollama must be running)
ollama pull qwen2.5:1.5b

# 5. Copy environment config
cp .env.example .env
```

---

## Usage

### CLI

```bash
python main.py
```

```
╔════════════════════════════════════════════╗
║             AeroMind  v0.4                 ║
╚════════════════════════════════════════════╝

User: Design a PID controller for a quadrotor

────────── Scheduler ──────────
{'mode': 'deep', 'memory': True, 'reasoning': True, 'critic': True, 'category': 'engineering'}

────────── Planner + Reasoner ──────────
...

── FINAL RESPONSE ──
...
```

**Built-in CLI commands:**

| Command | Action |
|---------|--------|
| `sparse report` | Show learned module effectiveness per category |
| `sleep now` | Manually trigger memory consolidation |
| `exit` / `quit` | Shutdown and save session |

### REST API

```bash
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000
```

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Full cognitive loop, streamed SSE |
| `POST` | `/chat/simple` | Direct LLM call, streamed SSE |
| `GET`  | `/health` | Liveness + cache stats |
| `GET`  | `/memory?limit=10` | Recent memory log |
| `GET`  | `/graph/stats` | Knowledge graph node/edge count |
| `GET`  | `/graph/query?concept=pid` | Query knowledge graph |
| `GET`  | `/session` | Current session summary |
| `DELETE` | `/session` | Clear session memory |
| `POST` | `/memory/sleep` | Trigger memory consolidation |
| `GET`  | `/sparse/report` | Module effectiveness stats |
| `GET`  | `/identity/history` | Past session summaries |

**Example — stream a response:**

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain IMU sensor fusion"}' \
  --no-buffer
```

Each SSE event is:
```json
{"type": "token",  "content": "..."}   // streaming token
{"type": "status", "content": "..."}   // pipeline stage
{"type": "done",   "content": "..."}   // full assembled answer
{"type": "meta",   "content": {...}}   // plan, budget, confidence, KG stats
```

### Configuration

Edit `config/settings.py` to tune:

```python
MODEL_FAST   = "qwen2.5:1.5b"   # swap model here
NUM_THREADS  = 4                  # set to your physical core count
KEEP_ALIVE   = "60m"             # how long to keep model in RAM

NUM_PREDICT  = {"internal": 256, "simple": 300, "medium": 800, "complex": 2000}
NUM_CTX      = {"internal": 512, "simple": 1024, "medium": 2048, "complex": 4096}

CONFIDENCE_RETRY_THRESHOLD = 55  # retry below this score
```

---

## How It Learns

Every turn improves the system without retraining the model:

1. **Vector Memory** — stores every (question, answer, reflection, confidence) as a semantic embedding. Recalled on similar future questions.
2. **Knowledge Graph** — extracts concept triples from every answer. Builds a growing structured knowledge base.
3. **Reflection** — after each answer, reflects on plan quality, missed reasoning, and stores the lesson.
4. **Sparse Activation** — tracks which modules improve confidence per task category. Over time, skips modules that don't help.
5. **Sleep Cycle** — background thread merges near-duplicate memories and prunes low-quality ones.

---

## Roadmap

| Version | Status | Features |
|---------|--------|----------|
| v0.1 | ✅ | Ollama integration, streaming, CPU support |
| v0.2 | ✅ | Modular architecture, parallel calls, inference cache |
| v0.3 | ✅ | Knowledge graph, reflection, tool use, session memory, REST API |
| v0.4 | ✅ | Sparse activation, sleep cycle, execution loop, confidence retry, session identity |
| v0.5 | 🔜 | Hybrid symbolic reasoning, world model |
| v0.6 | 🔜 | Hierarchical planning, adaptive reasoning depth |
| v1.0 | 🔜 | LoRA self-fine-tuning adapter |

See [NEXT_FEATURES.md](NEXT_FEATURES.md) for the full research roadmap.

---

## Philosophy

The language model is a reasoning engine — not the entire intelligence.

AeroMind's thesis is that architectural depth can substitute for parameter scale. A 1.5B model with memory, structured knowledge, reflection, and sparse activation should outperform a naive call to a much larger model on well-defined tasks — while running on a laptop, consuming a fraction of the energy.

This is a research prototype. Everything is experimental.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

MIT — see [LICENSE](LICENSE).
