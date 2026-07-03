"""
AeroMind Configuration — v0.9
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

# ── KV Cache prefix pinning — Research Problem R11 (KV Fragmentation) ────────
# num_keep: number of tokens from the START of the prompt to pin in the KV
# cache and never evict. This covers the system prompt tokens so they are
# never re-computed when the context window shifts.
# The system prompt for AeroMind is ~25 tokens; 32 gives a safe margin.
# Set to 0 to disable (default Ollama behaviour).
NUM_KEEP = 32

# ── Memory layout — Research Problem R1 (Memory Bandwidth) ───────────────────
# use_mmap: let the OS memory-map the model weights file instead of loading
# the entire file into RAM upfront. On CPU inference this reduces startup
# time and allows the OS page cache to handle weight eviction intelligently.
# Recommended: True for machines with limited RAM.
USE_MMAP  = True

# use_mlock: lock model weights into physical RAM after loading so the OS
# never pages them to swap. Eliminates page-fault stalls during inference.
# Recommended: True if you have enough free RAM for the full model.
# Set to False on low-memory machines to avoid OOM.
USE_MLOCK = False

# numa: hint to Ollama to use NUMA-aware memory allocation.
# Useful on multi-socket servers where cross-socket memory access is slow.
# Safe to leave False on single-socket desktops/laptops.
NUMA = False

# ── Weight quantization — Research Problem R12 (Weight Loading) ───────────────
# Quantization is selected via the MODEL_FAST / MODEL_DEEP tag at the Ollama
# level (e.g. "qwen2.5:1.5b-q4_k_m" vs "qwen2.5:1.5b-q8_0").
# The setting below documents the expected quant level so brain.py can log
# it in cache_stats() for monitoring. No runtime effect — change via model tag.
#
# Common options:
#   q4_k_m  — 4-bit, good quality/speed tradeoff on CPU  (recommended)
#   q5_k_m  — 5-bit, better quality, ~25% more memory bandwidth
#   q8_0    — 8-bit, near-FP16 quality, 2× the bandwidth of q4
#   f16     — full FP16, highest quality, highest bandwidth cost
MODEL_QUANT = "q4_k_m"   # informational — matches the tag in MODEL_FAST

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
