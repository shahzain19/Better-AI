"""
AeroMind Configuration
Central place for all tunable constants.
"""

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_FAST   = "qwen2.5:1.5b"
MODEL_DEEP   = "qwen2.5:1.5b"   # swap to a larger model later without touching code

# ── Inference ─────────────────────────────────────────────────────────────────
NUM_THREADS  = 4                 # match physical CPU core count
KEEP_ALIVE   = "60m"            # keep model loaded between calls

# Per-budget num_predict caps — passed directly to Ollama to hard-stop generation.
# This is the single biggest speed lever: the model stops as soon as it hits the
# cap instead of running until it decides to stop.
NUM_PREDICT = {
    "simple":   300,
    "medium":   800,
    "complex": 2000,
    "internal": 256,   # all silent sub-calls (router, planner, reasoner, etc.)
}

# num_ctx: context window Ollama allocates.  Smaller = faster KV-cache fill.
NUM_CTX = {
    "simple":  1024,
    "medium":  2048,
    "complex": 4096,
    "internal": 512,
}

# ── Token budgets ─────────────────────────────────────────────────────────────
TOKENS_SIMPLE  = 300
TOKENS_MEDIUM  = 800
TOKENS_COMPLEX = 2000

# ── Memory ────────────────────────────────────────────────────────────────────
VECTOR_DB_PATH     = "data/vector_db"
MEMORY_RECALL_K    = 3
EMBED_MODEL        = "all-MiniLM-L6-v2"

# ── Context compression ────────────────────────────────────────────────────────
MAX_CONTEXT_CHARS  = 3000

# ── Knowledge graph extraction ────────────────────────────────────────────────
KG_EXTRACT_MAX_CHARS = 800   # sweet-spot for 1.5B; longer inputs waste tokens

# ── Confidence-gated retry ─────────────────────────────────────────────────────
CONFIDENCE_RETRY_THRESHOLD = 55   # retry if confidence score < this

# ── Sparse activation ─────────────────────────────────────────────────────────
SPARSE_STATS_PATH = "data/sparse_stats.json"

# ── Session identity ──────────────────────────────────────────────────────────
SESSIONS_PATH = "data/sessions.json"

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_DIR       = "logs"
SESSION_LOG   = "logs/session_log.jsonl"   # append-only JSONL (fast, no full-rewrite)
