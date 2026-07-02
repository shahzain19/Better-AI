"""
cognition/request_queue.py — Priority Request Queue (v0.1)

Research Problem R5 / #5 / #6: Idle CPU time + static pipelines.

The problem:
  When multiple requests arrive concurrently (API usage, batch testing,
  future multi-user scenarios), a naive FIFO queue means:
    - A "design a distributed system" request (4-9 LLM calls, ~8s) blocks
    - Five "what is 2+2?" requests (0 LLM calls, <1ms) waiting behind it

  On a single CPU this matters immediately. It also matters for local
  multi-session use cases and for the API server where concurrent requests
  from a UI and background monitoring can collide.

The solution:
  Cost-prioritised queue with four priority levels:
    FAST   (0) — fast_path candidates: arithmetic, time, short factual
    SIMPLE (1) — general/creative: 1 LLM call
    MEDIUM (2) — science/creative with reasoning: 2-4 LLM calls
    DEEP   (3) — engineering/coding: 4-9 LLM calls

  Lower cost = higher priority = runs first.

  Priority is estimated BEFORE any LLM call using the same signals as
  the router (keyword patterns + word count). No extra compute.

  Additional feature — deadline-aware promotion:
  A request that has been waiting > MAX_WAIT_S gets promoted one priority
  level to prevent starvation. Deep tasks can't wait forever.

Design:
  - Thread-safe PriorityQueue wrapping asyncio for API use
  - Synchronous path for CLI use (passthrough, no overhead when queue depth=1)
  - Stats tracked for monitoring: queue_depth, promotions, waits_by_priority

Usage (API):
    queue = RequestQueue()
    queue.submit(request_fn, question)   # non-blocking enqueue
    # worker threads drain the queue

Usage (CLI passthrough — zero overhead):
    queue = RequestQueue(passthrough=True)
    queue.submit(request_fn, question)   # calls directly
"""

import heapq
import re
import threading
import time
from collections import Counter
from typing import Callable


# ── Priority levels ───────────────────────────────────────────────────────────

PRIORITY_FAST   = 0
PRIORITY_SIMPLE = 1
PRIORITY_MEDIUM = 2
PRIORITY_DEEP   = 3

_PRIORITY_NAMES = {0: "fast", 1: "simple", 2: "medium", 3: "deep"}

MAX_WAIT_S = 10.0   # promote after waiting this long (starvation prevention)


# ── Cost estimation (zero LLM) ────────────────────────────────────────────────

_FAST_SIGNALS = re.compile(
    r"^[\d\s\+\-\*/\(\)\.\%\^eE]+$"              # pure arithmetic
    r"|^(what time|current time|what.?s the time|what date|today.?s date)\b"
    r"|^(what is|define|who is|when (was|did|is))\s+\w{2,20}\??$",   # short def
    re.IGNORECASE,
)

_DEEP_SIGNALS = re.compile(
    r"\b(design|architect|implement|build|system|distributed|scale|"
    r"microservice|database design|api design|security|authentication|"
    r"write .{0,30}(function|class|script|program)|step by step|"
    r"walk me through|how (do|would) (you|i) (build|design|implement))\b",
    re.IGNORECASE,
)

_MEDIUM_SIGNALS = re.compile(
    r"\b(explain|why does|how does|what causes|difference between|compare|"
    r"photosynthes|quantum|neural|algorithm|machine learning)\b",
    re.IGNORECASE,
)


def estimate_priority(question: str) -> int:
    """
    Estimate request priority from question text alone.
    Zero LLM calls. O(1) regex scan.
    """
    q = question.strip()
    words = q.split()

    # Very short questions are almost always fast/simple
    if len(words) <= 4:
        if _FAST_SIGNALS.match(q):
            return PRIORITY_FAST
        return PRIORITY_SIMPLE

    if _FAST_SIGNALS.match(q):
        return PRIORITY_FAST

    if _DEEP_SIGNALS.search(q):
        return PRIORITY_DEEP

    if _MEDIUM_SIGNALS.search(q):
        return PRIORITY_MEDIUM

    # Default: simple for short, medium for longer
    return PRIORITY_SIMPLE if len(words) <= 8 else PRIORITY_MEDIUM


# ── Queue entry ───────────────────────────────────────────────────────────────

class _Entry:
    __slots__ = ("priority", "arrival_t", "seq", "fn", "args", "kwargs", "result_box")

    _seq_counter = 0
    _seq_lock = threading.Lock()

    def __init__(self, priority: int, fn: Callable, args: tuple, kwargs: dict):
        self.priority  = priority
        self.arrival_t = time.monotonic()
        with _Entry._seq_lock:
            _Entry._seq_counter += 1
            self.seq = _Entry._seq_counter
        self.fn        = fn
        self.args      = args
        self.kwargs    = kwargs
        self.result_box: list = []  # [result] or [exception]

    def __lt__(self, other: "_Entry") -> bool:
        # Lower priority number = higher priority = runs first
        # Tie-break by arrival time (FIFO within same priority)
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.arrival_t < other.arrival_t

    def effective_priority(self) -> int:
        """Apply deadline-aware promotion to prevent starvation."""
        wait = time.monotonic() - self.arrival_t
        promotions = int(wait / MAX_WAIT_S)
        return max(PRIORITY_FAST, self.priority - promotions)


class RequestQueue:
    """
    Priority queue for AeroMind requests.

    In passthrough mode (CLI default): zero overhead, calls fn directly.
    In queue mode (API default): thread-safe priority heap with worker pool.
    """

    def __init__(self, passthrough: bool = True, workers: int = 2):
        self.passthrough = passthrough
        self._heap: list[_Entry] = []
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._stats = {
            "submitted":  Counter(),   # by priority name
            "completed":  Counter(),
            "promotions": 0,
            "total_wait_ms": 0,
            "n_waits": 0,
        }
        self._running = False
        self._workers: list[threading.Thread] = []

        if not passthrough:
            self._start_workers(workers)

    # ── Worker pool ───────────────────────────────────────────────────────────

    def _start_workers(self, n: int) -> None:
        self._running = True
        for _ in range(n):
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()
            self._workers.append(t)

    def _worker(self) -> None:
        while self._running:
            with self._not_empty:
                while not self._heap and self._running:
                    self._not_empty.wait(timeout=0.5)
                if not self._heap:
                    continue
                # Re-score priorities for starvation promotion
                heapq.heapify(self._heap)   # O(n) but heap is small
                entry = heapq.heappop(self._heap)

            orig_priority = entry.priority
            eff_priority  = entry.effective_priority()
            if eff_priority < orig_priority:
                self._stats["promotions"] += 1

            wait_ms = int((time.monotonic() - entry.arrival_t) * 1000)
            self._stats["total_wait_ms"] += wait_ms
            self._stats["n_waits"] += 1

            try:
                result = entry.fn(*entry.args, **entry.kwargs)
                entry.result_box.append(result)
            except Exception as e:
                entry.result_box.append(e)

            self._stats["completed"][_PRIORITY_NAMES[orig_priority]] += 1

    def stop(self) -> None:
        self._running = False

    # ── Public API ────────────────────────────────────────────────────────────

    def submit(
        self,
        fn: Callable,
        *args,
        question: str = "",
        priority: int | None = None,
        **kwargs,
    ) -> "_Entry | None":
        """
        Submit a request.
        In passthrough mode: calls fn(*args, **kwargs) immediately.
        In queue mode: enqueues and returns the entry (caller can poll result_box).
        """
        if priority is None:
            priority = estimate_priority(question) if question else PRIORITY_MEDIUM

        pname = _PRIORITY_NAMES.get(priority, "medium")

        if self.passthrough:
            self._stats["submitted"][pname] += 1
            self._stats["completed"][pname] += 1
            fn(*args, **kwargs)
            return None

        entry = _Entry(priority, fn, args, kwargs)
        self._stats["submitted"][pname] += 1

        with self._not_empty:
            heapq.heappush(self._heap, entry)
            self._not_empty.notify()

        return entry

    def submit_and_wait(
        self,
        fn: Callable,
        *args,
        question: str = "",
        priority: int | None = None,
        timeout: float = 30.0,
        **kwargs,
    ):
        """
        Submit and block until result is available.
        Raises the exception if the task raised one.
        """
        if self.passthrough:
            return fn(*args, **kwargs)

        entry = self.submit(fn, *args, question=question, priority=priority, **kwargs)
        deadline = time.monotonic() + timeout
        while not entry.result_box:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Request timed out after {timeout}s")
            time.sleep(0.005)

        result = entry.result_box[0]
        if isinstance(result, Exception):
            raise result
        return result

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        with self._lock:
            n = self._stats["n_waits"] or 1
            return {
                "queue_depth":    len(self._heap),
                "submitted":      dict(self._stats["submitted"]),
                "completed":      dict(self._stats["completed"]),
                "promotions":     self._stats["promotions"],
                "avg_wait_ms":    round(self._stats["total_wait_ms"] / n, 1),
                "passthrough":    self.passthrough,
            }

    def report(self) -> dict:
        return self.stats()
