"""
core/brain.py — Inference engine (v0.9)

Optimisation stack:
  1. Exact prompt cache (SHA-256, whitespace-normalised)
     → deterministic sub-calls hit cache on repeated prompts.
  2. Semantic response cache (cosine similarity on sentence embeddings)
     → "what is 2+2" and "2+2=?" both hit the same cached answer.
     → Solves Research Problem 3 / Problem 8.
  3. Adaptive num_ctx from actual prompt length
     → allocate the KV-cache window to fit the prompt + output, not a
        fixed tier bucket. Smaller window = faster per-token fill.
     → Solves Research Problem 2 (KV cache waste).
  4. num_predict hard-caps per level → model stops at budget, not whenever.
  5. keep_alive=60m → no model reload overhead between calls.
  6. think_silent never streams → no per-token print overhead on sub-calls.
  7. Streamed calls never served from cache → fixes silent streaming bug.
  8. Dynamic model routing (v0.7)
     → think_fast routes to MODEL_DEEP for "complex" level if a distinct
        deep model is configured in settings. think_silent always uses
        MODEL_FAST — sub-calls are cheap by design and don't need a large model.
     → Solves Research Problem R4 (most prompts don't need a huge model)
        by applying the inverse: hard problems can use a bigger model when
        one is available, while simple/internal calls stay on the fast model.
  9. KV prefix pinning via num_keep (v0.9)
     → The system prompt tokens are pinned in the KV cache and never evicted.
     → When the context window shifts between turns, the model doesn't
        re-encode the system prompt from scratch every call.
     → Solves Research Problem R11 (KV fragmentation) at the software level.
 10. Memory layout options: use_mmap, use_mlock, numa (v0.9)
     → use_mmap: OS memory-maps weight file instead of loading it all upfront.
        Reduces startup time; OS page cache handles weight eviction.
     → use_mlock: locks weights in physical RAM, prevents paging to swap.
        Eliminates page-fault stalls mid-inference.
     → numa: NUMA-aware allocation for multi-socket machines.
     → Solves Research Problem R1 (memory bandwidth) at the software layer.
"""

import hashlib
import re
import time
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer
from config.settings import (
    MODEL_FAST, MODEL_DEEP,
    NUM_THREADS, KEEP_ALIVE,
    NUM_PREDICT, NUM_CTX,
    EMBED_MODEL,
    SEMANTIC_CACHE_THRESHOLD,
    SEMANTIC_CACHE_MAX_ENTRIES,
    NUM_KEEP, USE_MMAP, USE_MLOCK, NUMA,
)

# ── Exact-match cache ─────────────────────────────────────────────────────────
_exact_cache: dict[str, str] = {}

# ── Semantic cache ────────────────────────────────────────────────────────────
# Stores (embedding, prompt, response) tuples.
# On each silent call: embed the prompt, find cosine-nearest entry.
# If similarity >= SEMANTIC_CACHE_THRESHOLD → return cached response.
_sem_encoder: SentenceTransformer | None = None
_sem_entries: list[dict] = []   # {"emb": np.ndarray, "prompt": str, "resp": str}

def _get_encoder() -> SentenceTransformer:
    global _sem_encoder
    if _sem_encoder is None:
        _sem_encoder = SentenceTransformer(EMBED_MODEL)
    return _sem_encoder


def _sem_embed(text: str) -> np.ndarray:
    return _get_encoder().encode(text, normalize_embeddings=True)


def _sem_lookup(prompt: str) -> str | None:
    """Return cached response if a semantically similar prompt exists."""
    if not _sem_entries:
        return None
    query_emb = _sem_embed(prompt)
    best_sim = -1.0
    best_resp = None
    for entry in _sem_entries:
        sim = float(np.dot(query_emb, entry["emb"]))
        if sim > best_sim:
            best_sim = sim
            best_resp = entry["resp"]
    if best_sim >= SEMANTIC_CACHE_THRESHOLD:
        return best_resp
    return None


def _sem_store(prompt: str, response: str) -> None:
    """Store a prompt→response pair in the semantic cache."""
    if len(_sem_entries) >= SEMANTIC_CACHE_MAX_ENTRIES:
        _sem_entries.pop(0)  # evict oldest (FIFO)
    emb = _sem_embed(prompt)
    _sem_entries.append({"emb": emb, "prompt": prompt, "resp": response})


# ── Stats ─────────────────────────────────────────────────────────────────────
_stats = {
    "calls": 0, "exact_hits": 0, "sem_hits": 0,
    "tokens_saved": 0, "total_ms": 0,
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _exact_key(model: str, prompt: str) -> str:
    norm = _normalize(prompt)
    return hashlib.sha256(f"{model}||{norm}".encode()).hexdigest()


# ── Adaptive num_ctx ──────────────────────────────────────────────────────────

def _adaptive_ctx(prompt: str, level: str) -> int:
    """
    Compute num_ctx from actual prompt length + expected output tokens.
    Allocates just enough KV-cache window — no more.
    Tokens ≈ chars / 3.5 (rough but consistent for English).
    """
    prompt_tokens = max(64, len(prompt) // 4)
    output_tokens = NUM_PREDICT.get(level, 256)
    needed = prompt_tokens + output_tokens + 64   # 64 token safety margin
    # Clamp to tier ceiling so we don't exceed what the model supports
    tier_max = NUM_CTX.get(level, 512)
    return min(needed, tier_max)


# ── System prompt ─────────────────────────────────────────────────────────────
_SYSTEM = (
    "You are AeroMind — a precise local AI. "
    "Be accurate, concise, and flag uncertainty. No padding."
)


# ── Core call ─────────────────────────────────────────────────────────────────

def _call(
    model: str,
    system: str,
    prompt: str,
    stream: bool,
    level: str = "internal",
) -> str:
    t0 = time.monotonic()

    # ── 1. Exact cache (silent calls only) ────────────────────────────────────
    if not stream:
        key = _exact_key(model, prompt)
        if key in _exact_cache:
            _stats["exact_hits"] += 1
            _stats["tokens_saved"] += NUM_PREDICT.get(level, 192)
            return _exact_cache[key]

        # ── 2. Semantic cache (silent calls only) ─────────────────────────────
        sem_hit = _sem_lookup(prompt)
        if sem_hit is not None:
            _stats["sem_hits"] += 1
            _stats["tokens_saved"] += NUM_PREDICT.get(level, 192)
            # Promote to exact cache so future identical calls are O(1)
            _exact_cache[key] = sem_hit
            return sem_hit

    _stats["calls"] += 1

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    ctx = _adaptive_ctx(prompt, level)

    options = {
        "num_thread":  NUM_THREADS,
        "keep_alive":  KEEP_ALIVE,
        "num_predict": NUM_PREDICT.get(level, 192),
        "num_ctx":     ctx,
        # R11: pin system-prompt tokens in KV cache — never re-encoded on shift
        "num_keep":    NUM_KEEP,
        # R1: memory layout hints — mmap avoids full upfront load, mlock
        # prevents swap stalls, numa helps multi-socket machines
        "use_mmap":    USE_MMAP,
        "use_mlock":   USE_MLOCK,
        "numa":        NUMA,
    }

    if stream:
        response_stream = ollama.chat(
            model=model, messages=messages, stream=True, options=options,
        )
        tokens = []
        for chunk in response_stream:
            token = chunk["message"]["content"]
            print(token, end="", flush=True)
            tokens.append(token)
        print()
        result = "".join(tokens)
        # Streamed final answers: don't cache — prompt contains dynamic context
    else:
        response = ollama.chat(
            model=model, messages=messages, stream=False, options=options,
        )
        result = response["message"]["content"]
        # Store in both exact and semantic caches
        _exact_cache[_exact_key(model, prompt)] = result
        _sem_store(prompt, result)

    _stats["total_ms"] += int((time.monotonic() - t0) * 1000)
    return result


# ── Public API ────────────────────────────────────────────────────────────────

def think_fast(prompt: str, level: str = "medium") -> str:
    """
    Streamed call — user-visible final answer.
    Routes to MODEL_DEEP for complex-level tasks if a distinct deep model
    is configured. Falls back to MODEL_FAST if they are the same.
    """
    model = MODEL_DEEP if (level == "complex" and MODEL_DEEP != MODEL_FAST) else MODEL_FAST
    return _call(model, _SYSTEM, prompt, stream=True, level=level)


def think_silent(prompt: str, level: str = "internal") -> str:
    """
    Non-streamed call — all internal sub-tasks.
    Always uses MODEL_FAST regardless of level — sub-calls are cheap by design.
    """
    return _call(MODEL_FAST, _SYSTEM, prompt, stream=False, level=level)


def cache_stats() -> dict:
    return dict(_stats)
