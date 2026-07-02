"""
cognition/context.py — Relevance-scored context assembly (v0.9)

Research Problem R6 / #7: Context Windows Are Becoming Ridiculous.

Previous version: dumb character-budget truncation — kept the *first*
N chars of each section, discarding everything past the limit regardless
of relevance. A memory entry mentioning the exact concept needed could be
cut simply because it appeared third in the list.

This version: relevance-scored sentence selection.

Algorithm (zero LLM, zero embeddings):
  1. Tokenise question into content words (stop-word filtered).
  2. For every section, split into sentences.
  3. Score each sentence by term overlap with question tokens.
  4. Keep the highest-scoring sentences that fit within the char budget.
  5. Preserve original sentence order within each section (not rank order).

Additional upgrade — semantic deduplication across sections:
  Before final assembly, remove sentences that are near-duplicates of
  already-selected sentences (Jaccard similarity ≥ 0.6). This handles
  the case where vector memory, KG context, and session all say the same
  thing in slightly different words — a real source of context bloat.

Priority order (unchanged — structural sections first):
  1. ANALYSIS (reasoning)  — 600 chars
  2. PLAN                  — 300 chars
  3. MEMORY                — 400 chars
  4. SESSION               — 300 chars

Why this matters on CPU:
  Every character that enters the context window costs KV-cache entries.
  Relevance scoring ensures we're spending those entries on the sentences
  most likely to affect the answer, not whatever happened to come first.
"""

import re
from collections import Counter
from config.settings import MAX_CONTEXT_CHARS

# Per-section character budgets
_BUDGETS = {
    "reasoning": 600,
    "plan":      300,
    "memory":    400,
    "session":   300,
}

_STOP = frozenset({
    "a","an","the","is","are","was","were","be","to","of","in","for","on",
    "with","and","or","but","not","i","me","my","you","it","this","that",
    "we","they","he","she","at","by","from","as","do","did","have","has",
    "had","will","would","could","should","also","just","what","how","why",
    "when","where","who","which","can","if","then","so","its","their",
})


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tokenise(text: str) -> set[str]:
    """Content words from text, stop-word filtered, lowercased."""
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return {w for w in words if w not in _STOP}


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, filter out trivial fragments."""
    raw = re.split(r"(?<=[.!?\n])\s+", text.strip())
    return [s.strip() for s in raw if len(s.split()) >= 3]


def _score_sentence(sentence: str, query_tokens: set[str]) -> float:
    """
    Score a sentence by content-word overlap with query tokens.
    Normalised by sentence length to avoid favouring long sentences.
    """
    if not query_tokens:
        return 0.5  # neutral — no query signal
    sent_tokens = _tokenise(sentence)
    if not sent_tokens:
        return 0.0
    overlap = len(query_tokens & sent_tokens)
    # Normalise: overlap / sqrt(|query| * |sentence|) — geometric mean
    score = overlap / ((len(query_tokens) * len(sent_tokens)) ** 0.5)
    return score


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _select_sentences(text: str, budget: int, query_tokens: set[str]) -> str:
    """
    Select the highest-scoring sentences that fit within `budget` chars.
    Returns selected sentences in their original order.
    """
    if not text:
        return ""
    if len(text) <= budget:
        return text

    sentences = _split_sentences(text)
    if not sentences:
        return text[:budget]

    # Score
    scored = [(i, s, _score_sentence(s, query_tokens)) for i, s in enumerate(sentences)]
    # Sort by score desc, then take sentences greedily until budget
    scored_sorted = sorted(scored, key=lambda x: x[2], reverse=True)

    selected_indices: set[int] = set()
    chars_used = 0
    for idx, sent, _ in scored_sorted:
        if chars_used + len(sent) + 1 > budget:
            continue
        selected_indices.add(idx)
        chars_used += len(sent) + 1

    if not selected_indices:
        # Fallback: just take first sentence that fits
        for s in sentences:
            if len(s) <= budget:
                return s
        return text[:budget]

    # Restore original order
    result_sentences = [sentences[i] for i in sorted(selected_indices)]
    return " ".join(result_sentences)


def _dedup_sentences(
    sections: list[tuple[str, str]],
    threshold: float = 0.6,
) -> list[tuple[str, str]]:
    """
    Remove near-duplicate sentences across sections.
    Sections are processed in priority order — earlier sections win on collision.

    Args:
        sections: list of (label, text) pairs in priority order
        threshold: Jaccard similarity above which a sentence is considered duplicate
    Returns:
        Deduplicated list of (label, text) pairs
    """
    seen_token_sets: list[set[str]] = []
    result = []

    for label, text in sections:
        sentences = _split_sentences(text)
        kept = []
        for s in sentences:
            tokens = _tokenise(s)
            is_dup = any(_jaccard(tokens, seen) >= threshold for seen in seen_token_sets)
            if not is_dup:
                kept.append(s)
                if tokens:
                    seen_token_sets.append(tokens)
        if kept:
            result.append((label, " ".join(kept)))

    return result


# ── Context manager ───────────────────────────────────────────────────────────

class ContextManager:
    """
    Builds context blocks for LLM prompts.

    Each section is relevance-scored against the question before selection.
    Near-duplicate sentences across sections are removed.
    Total output is capped at MAX_CONTEXT_CHARS.
    """

    def __init__(self, max_chars: int = MAX_CONTEXT_CHARS):
        self.max_chars = max_chars

    def build(
        self,
        question: str,
        memory: list[str] | None = None,
        plan: str = "",
        reasoning: str = "",
        session: str = "",
    ) -> str:
        query_tokens = _tokenise(question)

        # ── Section selection (relevance-scored) ──────────────────────────────
        raw_sections: list[tuple[str, str, int]] = []   # (label, text, budget)

        if reasoning:
            raw_sections.append(("ANALYSIS", reasoning, _BUDGETS["reasoning"]))
        if plan:
            raw_sections.append(("PLAN", plan, _BUDGETS["plan"]))
        if memory:
            mem_text = " | ".join(memory)
            raw_sections.append(("MEMORY", mem_text, _BUDGETS["memory"]))
        if session:
            raw_sections.append(("SESSION", session, _BUDGETS["session"]))

        # Score-select each section to its budget
        scored_sections: list[tuple[str, str]] = []
        for label, text, budget in raw_sections:
            selected = _select_sentences(text, budget, query_tokens)
            if selected:
                scored_sections.append((label, selected))

        # ── Cross-section deduplication ───────────────────────────────────────
        deduped = _dedup_sentences(scored_sections, threshold=0.6)

        # ── Assemble ──────────────────────────────────────────────────────────
        parts = [f"{label}:\n{text}" for label, text in deduped]
        assembled = "\n\n".join(parts)

        # Hard cap — cut at last newline within limit
        if len(assembled) > self.max_chars:
            assembled = assembled[:self.max_chars]
            last_nl = assembled.rfind("\n")
            if last_nl > self.max_chars * 0.7:
                assembled = assembled[:last_nl]

        return assembled
