"""
cognition/adaptive_depth.py — Adaptive Reasoning Depth (v0.1)

Tier 3 Research Item #14 / Research Problem R10 (Reasoning Overkill).

The problem:
  The scheduler assigns a fixed mode per category (deep/medium/fast).
  But "deep" doesn't mean "always 5 plan steps." A coding question about
  renaming a variable and one about designing a distributed cache both
  route to "deep" — but their actual complexity is completely different.

  The executor_loop already has early-exit, but it always *starts* the
  full loop. We're paying for steps we'll then early-exit out of.

The solution:
  Track per (category, question_complexity_bucket):
    - How many execution steps were actually used before early-exit
    - What confidence score resulted
    - Whether a retry fired

  Over time, learn the minimum depth needed to hit the confidence
  threshold for each bucket. Feed this back to the executor as a
  recommended step budget, overriding the MAX_STEPS ceiling.

Complexity bucketing (zero LLM):
  - word_count ≤ 8:              "simple"
  - word_count ≤ 15:             "medium"
  - contains multi-part signals: "multi"
  - else:                        "complex"

Storage: data/adaptive_depth.json
Format:
  {
    "coding": {
      "simple":  {"avg_steps": 1.2, "avg_conf": 82, "n": 15, "skip_plan": true},
      "complex": {"avg_steps": 3.1, "avg_conf": 74, "n": 8,  "skip_plan": false}
    }
  }
"""

import json
import os
import re

DEPTH_STATS_PATH = "data/adaptive_depth.json"
ALPHA = 0.25          # EMA smoothing
CONF_TARGET = 68      # confidence we're happy with — don't need more steps than this
MIN_OBS = 3           # observations before applying learned depth


_MULTI_SIGNALS = re.compile(
    r"\b(and also|as well as|compare|difference between|both|"
    r"multi.?step|walk me through|step by step|explain each|"
    r"list (all|every|the) .{0,20}(ways|reasons|steps))\b",
    re.IGNORECASE,
)


def _bucket(question: str) -> str:
    words = question.split()
    n = len(words)
    if n <= 8:
        return "simple"
    if _MULTI_SIGNALS.search(question):
        return "multi"
    if n <= 15:
        return "medium"
    return "complex"


class AdaptiveDepth:
    """
    Learns the minimum execution depth needed per (category, complexity).

    Usage:
        ad = AdaptiveDepth()
        max_steps = ad.recommend(category, question)   # before exec loop
        ad.record(category, question, steps_used, confidence, retried)  # after
    """

    def __init__(self):
        self._stats: dict = self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> dict:
        if os.path.exists(DEPTH_STATS_PATH):
            try:
                with open(DEPTH_STATS_PATH) as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save(self) -> None:
        os.makedirs(os.path.dirname(DEPTH_STATS_PATH), exist_ok=True)
        with open(DEPTH_STATS_PATH, "w") as f:
            json.dump(self._stats, f, indent=2)

    def _get_slot(self, category: str, bucket: str) -> dict:
        if category not in self._stats:
            self._stats[category] = {}
        if bucket not in self._stats[category]:
            self._stats[category][bucket] = {
                "avg_steps": 3.0,   # start at middle assumption
                "avg_conf":  70.0,
                "n":         0,
                "skip_plan": False,
            }
        return self._stats[category][bucket]

    # ── Core API ──────────────────────────────────────────────────────────────

    def recommend(self, category: str, question: str) -> int:
        """
        Recommend max execution steps for this question.

        Returns an int between 1 and 5.
        Falls back to MAX_STEPS (5) until we have enough observations.
        """
        from cognition.executor_loop import MAX_STEPS
        bucket = _bucket(question)
        slot = self._get_slot(category, bucket)

        if slot["n"] < MIN_OBS:
            return MAX_STEPS    # not enough data yet — use default

        # If confidence is consistently good at low depth, cap steps
        avg_steps = slot["avg_steps"]
        avg_conf  = slot["avg_conf"]

        if avg_conf >= CONF_TARGET:
            # Round up avg + 1 buffer step, clamp to [1, MAX_STEPS]
            recommended = max(1, min(MAX_STEPS, int(avg_steps) + 1))
        else:
            # Not hitting target confidence — give full depth
            recommended = MAX_STEPS

        return recommended

    def should_skip_plan(self, category: str, question: str) -> bool:
        """
        Returns True if this category+bucket historically gets good results
        WITHOUT a plan (skipping the plan→exec loop entirely).
        """
        bucket = _bucket(question)
        slot = self._get_slot(category, bucket)
        if slot["n"] < MIN_OBS:
            return False
        return slot.get("skip_plan", False)

    def record(
        self,
        category: str,
        question: str,
        steps_used: int,
        confidence: float,
        retried: bool,
    ) -> None:
        """Record the outcome of a turn for future depth estimation."""
        bucket = _bucket(question)
        slot = self._get_slot(category, bucket)

        # Update EMAs
        slot["avg_steps"] = ALPHA * steps_used  + (1 - ALPHA) * slot["avg_steps"]
        slot["avg_conf"]  = ALPHA * confidence  + (1 - ALPHA) * slot["avg_conf"]
        slot["n"] += 1

        # Learn to skip plan: if avg steps < 1.5 and conf is good and no retries
        if (
            slot["avg_steps"] < 1.5
            and slot["avg_conf"] >= CONF_TARGET
            and not retried
            and slot["n"] >= MIN_OBS
        ):
            slot["skip_plan"] = True
        else:
            slot["skip_plan"] = False

        self._save()

    def report(self) -> dict:
        """Return a summary of learned depth stats."""
        out = {}
        for cat, buckets in self._stats.items():
            out[cat] = {}
            for bucket, s in buckets.items():
                out[cat][bucket] = {
                    "avg_steps":   round(s["avg_steps"], 2),
                    "avg_conf":    round(s["avg_conf"], 1),
                    "n":           s["n"],
                    "skip_plan":   s.get("skip_plan", False),
                    "recommended": (
                        max(1, min(5, int(s["avg_steps"]) + 1))
                        if s["n"] >= MIN_OBS else "learning"
                    ),
                }
        return out
