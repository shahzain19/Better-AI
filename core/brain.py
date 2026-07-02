"""
core/brain.py — Low-level inference wrapper.

Optimisation stack:
  1. SHA-256 cache with whitespace-normalized key
     → same semantic prompt, different spacing = same hit.
  2. num_predict hard-cap passed to Ollama per call level
     → model stops the moment it reaches the budget; no runaway generation.
  3. num_ctx sized to call level (internal=512, simple=1024, complex=4096)
     → smaller KV-cache = faster per-token; only pay for what you need.
  4. keep_alive=60m keeps weights in RAM between calls
     → eliminates the ~2-3s model-load overhead on every turn.
  5. think_silent never streams — saves the per-token print overhead
     for all internal sub-calls (router, planner, reasoner, critic, etc.)
"""

import hashlib
import re
import ollama
from config.settings import (
    MODEL_FAST, MODEL_DEEP,
    NUM_THREADS, KEEP_ALIVE,
    NUM_PREDICT, NUM_CTX,
)

# ── Shared in-process cache ────────────────────────────────────────────────────
_cache: dict[str, str] = {}
_stats = {"calls": 0, "hits": 0, "tokens_saved": 0}


def _normalize(text: str) -> str:
    """Collapse whitespace so minor prompt variations hit the cache."""
    return re.sub(r"\s+", " ", text).strip()


def _cache_key(model: str, prompt: str) -> str:
    norm = _normalize(prompt)
    return hashlib.sha256(f"{model}||{norm}".encode()).hexdigest()


_SYSTEM = (
    "You are AeroMind — a lightweight experimental AI. "
    "You value accuracy, reasoning, efficiency, and first-principles thinking."
)


def _call(
    model: str,
    system: str,
    prompt: str,
    stream: bool,
    level: str = "internal",   # "internal" | "simple" | "medium" | "complex"
) -> str:
    key = _cache_key(model, prompt)

    if key in _cache:
        _stats["hits"] += 1
        _stats["tokens_saved"] += NUM_PREDICT.get(level, 256)
        return _cache[key]

    _stats["calls"] += 1

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    options = {
        "num_thread":  NUM_THREADS,
        "keep_alive":  KEEP_ALIVE,
        "num_predict": NUM_PREDICT.get(level, 256),
        "num_ctx":     NUM_CTX.get(level, 512),
    }

    if stream:
        response_stream = ollama.chat(
            model=model,
            messages=messages,
            stream=True,
            options=options,
        )
        tokens = []
        for chunk in response_stream:
            token = chunk["message"]["content"]
            print(token, end="", flush=True)
            tokens.append(token)
        print()
        result = "".join(tokens)
    else:
        response = ollama.chat(
            model=model,
            messages=messages,
            stream=False,
            options=options,
        )
        result = response["message"]["content"]

    _cache[key] = result
    return result


def think_fast(prompt: str, level: str = "medium") -> str:
    """Streamed call for the final user-visible answer."""
    return _call(MODEL_FAST, _SYSTEM, prompt, stream=True, level=level)


def think_silent(prompt: str, level: str = "internal") -> str:
    """Non-streamed call for all internal sub-tasks."""
    return _call(MODEL_FAST, _SYSTEM, prompt, stream=False, level=level)


def cache_stats() -> dict:
    return dict(_stats)
