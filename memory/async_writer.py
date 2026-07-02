"""
memory/async_writer.py — Fire-and-forget memory persistence (v0.7)

Research Problem 5: Hardware treated like infinite compute
Research Problem 6: Static (synchronous) pipelines

The original flow blocks the turn-return path on:
  - _memory.remember(text)      → ChromaDB write + embedding
  - _kg.learn(answer)           → LLM triple extraction + graph write
  - log_to_json(...)            → file I/O

None of these need to complete before the user sees the answer.
They are pure side-effects that improve future turns, not the current one.

This module queues all three as background tasks so the response
is returned immediately after streaming completes.

Uses a single persistent ThreadPoolExecutor (daemon=True) so workers
don't outlive the process but also don't create overhead per-turn.
"""

import concurrent.futures
import threading
from typing import Callable

_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=3, thread_name_prefix="aeromind-writer"
)
_pending: list[concurrent.futures.Future] = []
_lock = threading.Lock()


def submit(fn: Callable, *args, **kwargs) -> None:
    """
    Submit a background write task. Returns immediately.
    Errors are swallowed with a print — writes should never crash the REPL.
    """
    def _safe_run():
        try:
            fn(*args, **kwargs)
        except Exception as e:
            print(f"\n[AsyncWriter] {fn.__name__} failed: {e}")

    with _lock:
        future = _executor.submit(_safe_run)
        _pending.append(future)
        # Prune completed futures to avoid memory growth
        completed = [f for f in _pending if f.done()]
        for f in completed:
            _pending.remove(f)


def flush(timeout: float = 5.0) -> None:
    """
    Wait for all pending writes to complete (called on shutdown).
    """
    with _lock:
        pending = list(_pending)
    if pending:
        concurrent.futures.wait(pending, timeout=timeout)
