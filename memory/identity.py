"""
memory/identity.py — Persistent Session Identity.

Each run gets a UUID. Metadata is appended to a JSONL log so the system
can look back at past sessions — topics, confidence trends, turn counts.

This is the foundation for personalisation: future versions can load a
user profile from past sessions and adapt tone, depth, or focus areas.
"""

import json
import os
import uuid
from datetime import datetime, timezone
from config.settings import SESSIONS_PATH

os.makedirs(os.path.dirname(SESSIONS_PATH), exist_ok=True)


class SessionIdentity:

    def __init__(self):
        self.session_id    = str(uuid.uuid4())
        self.started_at    = datetime.now(timezone.utc).isoformat()
        self.turn_count    = 0
        self.categories    : list[str]   = []
        self.confidence_scores: list[int] = []
        self.topics        : list[str]   = []

    # ── Record a turn ─────────────────────────────────────────────────────────

    def record_turn(self, category: str, confidence: int, topic: str) -> None:
        self.turn_count += 1
        self.categories.append(category)
        self.confidence_scores.append(confidence)
        self.topics.append(topic[:60])

    # ── Summarise ─────────────────────────────────────────────────────────────

    def avg_confidence(self) -> float:
        if not self.confidence_scores:
            return 0.0
        return round(sum(self.confidence_scores) / len(self.confidence_scores), 1)

    def dominant_category(self) -> str:
        if not self.categories:
            return "unknown"
        return max(set(self.categories), key=self.categories.count)

    def to_dict(self) -> dict:
        return {
            "session_id":    self.session_id,
            "started_at":    self.started_at,
            "ended_at":      datetime.now(timezone.utc).isoformat(),
            "turns":         self.turn_count,
            "avg_confidence":self.avg_confidence(),
            "dominant_category": self.dominant_category(),
            "topics":        self.topics,
        }

    # ── Persist ───────────────────────────────────────────────────────────────

    def save(self) -> None:
        """Append this session's summary to the sessions JSONL file."""
        with open(SESSIONS_PATH, "a") as f:
            f.write(json.dumps(self.to_dict()) + "\n")

    # ── History ───────────────────────────────────────────────────────────────

    @staticmethod
    def load_recent(limit: int = 5) -> list[dict]:
        if not os.path.exists(SESSIONS_PATH):
            return []
        lines = []
        with open(SESSIONS_PATH) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        lines.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return lines[-limit:]

    @staticmethod
    def print_history(limit: int = 5) -> None:
        sessions = SessionIdentity.load_recent(limit)
        if not sessions:
            print("No previous sessions.")
            return
        print(f"\n{'─'*40}")
        print(f"{'Session History':^40}")
        print(f"{'─'*40}")
        for s in sessions:
            print(
                f"  {s['started_at'][:10]}  "
                f"turns={s['turns']}  "
                f"conf={s['avg_confidence']}  "
                f"cat={s['dominant_category']}"
            )
        print(f"{'─'*40}\n")
