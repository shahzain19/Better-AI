"""
cognition/scheduler.py — Decides which cognitive modules to activate.
Reuses the router classification (already cached in brain) so no extra call.
"""

from cognition.router import classify


_PROFILES = {
    "engineering": {"mode": "deep",   "memory": True,  "reasoning": True,  "critic": True},
    "coding":      {"mode": "deep",   "memory": True,  "reasoning": True,  "critic": True},
    "science":     {"mode": "medium", "memory": True,  "reasoning": True,  "critic": False},
    "creative":    {"mode": "medium", "memory": False, "reasoning": False, "critic": False},
    "general":     {"mode": "fast",   "memory": False, "reasoning": False, "critic": False},
}


def schedule(task: str) -> dict:
    category = classify(task)
    return {**_PROFILES.get(category, _PROFILES["general"]), "category": category}
