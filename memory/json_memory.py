"""
memory/json_memory.py — Append-only JSONL conversation log.

JSONL (one JSON object per line) is far cheaper than rewriting the entire
JSON array on every turn — O(1) append vs O(n) full-file rewrite.
"""

import json
import os
from datetime import datetime, timezone
from config.settings import SESSION_LOG

os.makedirs(os.path.dirname(SESSION_LOG), exist_ok=True)


def save(entry: dict) -> None:
    entry = {**entry, "ts": datetime.now(timezone.utc).isoformat()}
    with open(SESSION_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


def get_recent(limit: int = 10) -> list[dict]:
    if not os.path.exists(SESSION_LOG):
        return []
    lines = []
    with open(SESSION_LOG, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    lines.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return lines[-limit:]
