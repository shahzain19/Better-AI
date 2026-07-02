"""
cognition/prefetch.py — Pre-retrieval layer (v0.7)

Research Problem 4: Retrieval Happens Too Late

Current broken flow:
  receive question → classify → reason → retrieve → answer
  The model starts processing *before* relevant context is available.

Fixed flow:
  receive question → classify → [retrieve ∥ build session] → reason → answer
  All retrieval completes before *any* LLM call fires.

This module fires all retrieval operations in parallel immediately after
classification — vector memory, knowledge graph, and session context —
so by the time the reasoner runs, everything is already in hand.

Returns a PreFetchResult with all context ready to use.
"""

import concurrent.futures
from dataclasses import dataclass, field


@dataclass
class PreFetchResult:
    knowledge:   list[str] = field(default_factory=list)
    kg_context:  str = ""
    session_ctx: str = ""
    fetched:     bool = False   # False = skipped (fast/simple mode)


def prefetch(
    question: str,
    plan: dict,
    budget: dict,
    memory,        # VectorMemory instance
    kg,            # KnowledgeGraph instance
    session,       # SessionMemory instance
    kg_keywords_fn,
) -> PreFetchResult:
    """
    Launch all retrieval in parallel before any LLM call.

    For fast/simple mode: only session context is fetched (cheap).
    For memory-enabled modes: vector recall + KG + session run concurrently.
    """
    result = PreFetchResult()

    if not (plan["memory"] and budget["memory"]):
        # Fast path: just session context, no vector/KG overhead
        result.session_ctx = session.build()
        return result

    result.fetched = True

    def _recall():
        return memory.recall(question)

    def _kg_query():
        keywords = kg_keywords_fn(question)
        parts = [r for kw in keywords if (r := kg.query(kw))]
        return "\n".join(parts[:2])[:400] if parts else ""

    def _session():
        return session.build()

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        f_recall  = pool.submit(_recall)
        f_kg      = pool.submit(_kg_query)
        f_session = pool.submit(_session)

        result.knowledge   = f_recall.result()
        result.kg_context  = f_kg.result()
        result.session_ctx = f_session.result()

    return result
