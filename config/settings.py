"""
AeroMind Configuration — v0.6
Central place for all tunable constants.
"""

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_FAST   = "qwen2.5:1.5b"
MODEL_DEEP   = "qwen2.5:1.5b"   # swap to a larger model without touching any other code

# ── Inference ─────────────────────────────────────────────────────────────────
NUM_THREADS  = 4                 # match physical CPU core count
KEEP_ALIVE   = "60m"             # keep weights in RAM — eliminates ~2s reload per call

# Per-level num_predict caps — model hard-stops here, not whenever it decides to.
NUM_PREDICT = {
    "simple":   250,    # short factual answers
    "medium":   700,    # explanations, science
    "complex": 1800,    # engineering, coding with code blocks
    "internal": 160,    # all silent sub-calls: router, planner, critic, etc.
}

# num_ctx: CEILING for adaptive KV-cache sizing.
# brain.py computes the actual ctx from prompt length + output budget.
# These are hard upper bounds, not the allocated size every call.
NUM_CTX = {
    "simple":  1024,
    "medium":  2048,
    "complex": 4096,
    "internal": 512,
}

# ── Token budgets (injected into final prompt as a soft hint) ─────────────────
TOKENS_SIMPLE  = 250
TOKENS_MEDIUM  = 700
TOKENS_COMPLEX = 1800

# ── Memory ────────────────────────────────────────────────────────────────────
VECTOR_DB_PATH     = "data/vector_db"
MEMORY_RECALL_K    = 3
EMBED_MODEL        = "all-MiniLM-L6-v2"

# ── Semantic response cache ───────────────────────────────────────────────────
# Cosine similarity threshold above which a cached response is reused.
# 0.92 = nearly identical meaning; lower = more aggressive reuse.
SEMANTIC_CACHE_THRESHOLD   = 0.92
SEMANTIC_CACHE_MAX_ENTRIES = 512   # in-process FIFO eviction after this

# ── Context assembly ──────────────────────────────────────────────────────────
MAX_CONTEXT_CHARS  = 2000   # total char budget across all context sections

# ── Knowledge graph extraction ────────────────────────────────────────────────
KG_EXTRACT_MAX_CHARS = 800

# ── Confidence-gated retry ────────────────────────────────────────────────────
CONFIDENCE_RETRY_THRESHOLD = 55

# ── Adaptive output budget estimation ────────────────────────────────────────
# Heuristic multipliers: expected output tokens ≈ input_words × multiplier.
# Used to pre-estimate generation length before inference begins.
# Solves Research Problem 3 / Problem 6.
OUTPUT_BUDGET_MULTIPLIERS = {
    "simple":   1.5,    # short answers
    "medium":   3.0,    # explanations
    "complex":  6.0,    # detailed technical answers
    "internal": 1.2,    # sub-call outputs are terse
}
# Hard floor/ceiling on estimated output tokens
OUTPUT_BUDGET_MIN = 40
OUTPUT_BUDGET_MAX = {
    "simple":  300,
    "medium":  800,
    "complex": 2000,
    "internal": 200,
}

# ── Sparse activation ─────────────────────────────────────────────────────────
SPARSE_STATS_PATH = "data/sparse_stats.json"

# ── Session identity ──────────────────────────────────────────────────────────
SESSIONS_PATH = "data/sessions.json"

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_DIR       = "logs"
SESSION_LOG   = "logs/session_log.jsonl"
