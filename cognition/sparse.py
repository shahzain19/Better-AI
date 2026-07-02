"""
cognition/sparse.py — Sparse Activation Controller.

The scheduler's profiles are fixed rules (engineering → always deep).
This module tracks which modules actually improved answers per category
and learns to disable modules that consistently add no value.

Algorithm:
  - After each turn, record which modules were active and the confidence score.
  - Per category, maintain an EMA (exponential moving average) of the
    confidence delta when each module is ON vs OFF.
  - If a module's EMA delta is negative or near-zero for a category, mark it
    as "skippable" for that category.
  - The scheduler can then consult sparse.should_use(category, module) before
    activating expensive modules.

This is the architecture-level efficiency the README describes — the system
learns to think less, not more, while preserving quality.
"""

import json
import os
from config.settings import SPARSE_STATS_PATH

os.makedirs(os.path.dirname(SPARSE_STATS_PATH), exist_ok=True)

ALPHA   = 0.2    # EMA smoothing factor
SKIP_IF = -0.02  # skip module if EMA delta is below this (hurts confidence)
MIN_OBS =  2     # observations needed before skipping (was 5 — lowered to learn faster)


class SparseActivation:

    def __init__(self):
        # stats[category][module] = {"on_conf": ema, "off_conf": ema, "n_on": int, "n_off": int}
        self._stats: dict = self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> dict:
        if os.path.exists(SPARSE_STATS_PATH):
            try:
                with open(SPARSE_STATS_PATH) as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save(self) -> None:
        with open(SPARSE_STATS_PATH, "w") as f:
            json.dump(self._stats, f, indent=2)

    # ── Update ────────────────────────────────────────────────────────────────

    def record(self, category: str, active_modules: list[str], confidence: float) -> None:
        """
        Record confidence for this turn.
        active_modules: list of module names that were ON (e.g. ["reasoning", "critic"])
        confidence: parsed score 0-100
        """
        all_modules = ["reasoning", "memory", "critic", "plan", "reflection", "tools"]

        if category not in self._stats:
            self._stats[category] = {}

        for mod in all_modules:
            if mod not in self._stats[category]:
                self._stats[category][mod] = {
                    "on_conf": 70.0, "off_conf": 70.0,
                    "n_on": 0,       "n_off": 0,
                }

            s = self._stats[category][mod]
            if mod in active_modules:
                s["on_conf"] = ALPHA * confidence + (1 - ALPHA) * s["on_conf"]
                s["n_on"]   += 1
            else:
                s["off_conf"] = ALPHA * confidence + (1 - ALPHA) * s["off_conf"]
                s["n_off"]   += 1

        self._save()

    # ── Query ─────────────────────────────────────────────────────────────────

    def should_use(self, category: str, module: str) -> bool:
        """
        Return True if the module should be activated for this category.
        Always True until we have enough observations.
        """
        try:
            s = self._stats[category][module]
            if s["n_on"] < MIN_OBS or s["n_off"] < MIN_OBS:
                return True   # not enough data yet
            delta = s["on_conf"] - s["off_conf"]
            return delta > SKIP_IF
        except KeyError:
            return True

    def override(self, plan: dict) -> dict:
        """
        Apply sparse activation to a scheduler plan.
        Returns the plan with modules potentially disabled based on learned stats.
        """
        cat = plan.get("category", "general")
        new_plan = dict(plan)

        if new_plan.get("reasoning") and not self.should_use(cat, "reasoning"):
            new_plan["reasoning"] = False

        if new_plan.get("memory") and not self.should_use(cat, "memory"):
            new_plan["memory"] = False

        if new_plan.get("critic") and not self.should_use(cat, "critic"):
            new_plan["critic"] = False

        return new_plan

    def report(self) -> dict:
        """Return a summary of learned module effectiveness per category."""
        report = {}
        for cat, modules in self._stats.items():
            report[cat] = {}
            for mod, s in modules.items():
                delta = round(s["on_conf"] - s["off_conf"], 2)
                report[cat][mod] = {
                    "delta":    delta,
                    "skip":     delta <= SKIP_IF and s["n_on"] >= MIN_OBS,
                    "n_on":     s["n_on"],
                    "n_off":    s["n_off"],
                }
        return report
