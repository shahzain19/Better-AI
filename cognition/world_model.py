"""
cognition/world_model.py — Persistent World Model (v0.1)

Tier 3 Research Item #12 / Research Problem R12.

The problem:
  Each conversation turn starts with zero awareness of the problem domain.
  The reasoner has to rediscover entity names, constraints, and known facts
  every single turn — even when working on the same project for 10 turns.

The solution:
  Maintain a lightweight in-memory + persisted model of the current domain:
    - Entities: named things the user is working with
    - States:   what is known/decided/pending about each entity
    - Facts:    established truths extracted from this session's answers
    - Constraints: limits, requirements, invariants mentioned by the user

  Updated after each answer. Injected into context as a compact block.
  Survives session (serialised to JSON). Cleared on explicit reset.

Design choices:
  - Extraction is a single LLM call on a 200-char prompt window (cheap).
  - No embeddings — pure JSON, no DB overhead.
  - Only stores what's been established, not the full conversation.
  - Hard cap: 20 entities, 30 facts — keeps context injection lean.

Example world model context block injected into prompts:
  [World Model]
  Entities: tcp_server (status: design), redis_cache (status: integrated)
  Facts: tcp_server uses 3-way handshake | redis_cache uses LRU eviction
  Constraints: must handle 10k connections | latency < 50ms
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional
from core.brain import think_silent

WORLD_MODEL_PATH = "data/world_model.json"
MAX_ENTITIES = 20
MAX_FACTS    = 30
MAX_CONSTRAINTS = 15


@dataclass
class WorldEntity:
    name:   str
    status: str = "mentioned"    # mentioned | designing | decided | complete
    notes:  str = ""


@dataclass
class WorldModel:
    entities:    dict[str, WorldEntity] = field(default_factory=dict)
    facts:       list[str]              = field(default_factory=list)
    constraints: list[str]              = field(default_factory=list)
    domain:      str                    = ""    # e.g. "distributed systems", "web app"
    turn_count:  int                    = 0


class WorldModelManager:
    """
    Manages a persistent world model that builds up over a session.

    Usage:
        wm = WorldModelManager()
        context_block = wm.get_context()          # inject before answering
        wm.update(question, answer, category)     # call after each turn
    """

    def __init__(self):
        self._model = self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> WorldModel:
        if os.path.exists(WORLD_MODEL_PATH):
            try:
                with open(WORLD_MODEL_PATH) as f:
                    data = json.load(f)
                entities = {
                    k: WorldEntity(**v)
                    for k, v in data.get("entities", {}).items()
                }
                return WorldModel(
                    entities=entities,
                    facts=data.get("facts", []),
                    constraints=data.get("constraints", []),
                    domain=data.get("domain", ""),
                    turn_count=data.get("turn_count", 0),
                )
            except Exception:
                pass
        return WorldModel()

    def _save(self) -> None:
        os.makedirs(os.path.dirname(WORLD_MODEL_PATH), exist_ok=True)
        data = {
            "entities": {
                k: {"name": v.name, "status": v.status, "notes": v.notes}
                for k, v in self._model.entities.items()
            },
            "facts":       self._model.facts,
            "constraints": self._model.constraints,
            "domain":      self._model.domain,
            "turn_count":  self._model.turn_count,
        }
        with open(WORLD_MODEL_PATH, "w") as f:
            json.dump(data, f, indent=2)

    # ── Context injection ──────────────────────────────────────────────────────

    def get_context(self) -> str:
        """
        Return a compact world model block to inject into prompts.
        Returns empty string if the model is still empty (no entities yet).
        """
        m = self._model
        if not m.entities and not m.facts:
            return ""

        lines = ["[World Model]"]

        if m.domain:
            lines.append(f"Domain: {m.domain}")

        if m.entities:
            entity_strs = []
            for name, e in list(m.entities.items())[:10]:   # top 10 only
                s = f"{name}"
                if e.status != "mentioned":
                    s += f" ({e.status})"
                if e.notes:
                    s += f": {e.notes[:60]}"
                entity_strs.append(s)
            lines.append("Entities: " + " | ".join(entity_strs))

        if m.facts:
            lines.append("Facts: " + " | ".join(m.facts[:10]))

        if m.constraints:
            lines.append("Constraints: " + " | ".join(m.constraints[:5]))

        return "\n".join(lines)

    def is_empty(self) -> bool:
        return not self._model.entities and not self._model.facts

    # ── Update ────────────────────────────────────────────────────────────────

    def update(self, question: str, answer: str, category: str = "general") -> None:
        """
        Extract world model updates from a Q&A turn.
        Only runs for engineering/coding/science turns — general/creative
        rarely produce domain state worth tracking.
        """
        if category not in ("engineering", "coding", "science"):
            return

        # Cheap extraction: small prompt, internal level
        extraction = think_silent(
            f"Extract world model updates from this Q&A turn.\n"
            f"Return JSON with keys: "
            f"entities (list of {{name, status, notes}}), "
            f"facts (list of short strings), "
            f"constraints (list of short strings), "
            f"domain (one phrase or empty string).\n"
            f"Only include concrete, established information. Max 3 of each.\n"
            f"Q: {question[:150]}\nA: {answer[:300]}\nJSON:",
            level="internal",
        )

        parsed = self._parse_extraction(extraction)
        self._merge(parsed)
        self._model.turn_count += 1
        self._save()

    def _parse_extraction(self, raw: str) -> dict:
        """Parse LLM JSON output — tolerant of formatting issues."""
        # Find the JSON block
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return {}
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            return {}

    def _merge(self, parsed: dict) -> None:
        """Merge extracted data into the running world model."""
        m = self._model

        # Domain (only set if not already known)
        if parsed.get("domain") and not m.domain:
            m.domain = str(parsed["domain"])[:50]

        # Entities
        for e in parsed.get("entities", [])[:3]:
            if not isinstance(e, dict):
                continue
            name = str(e.get("name", "")).lower().strip()[:40]
            if not name:
                continue
            if name in m.entities:
                # Update existing
                existing = m.entities[name]
                if e.get("status") and e["status"] != "mentioned":
                    existing.status = str(e["status"])[:20]
                if e.get("notes"):
                    existing.notes = str(e["notes"])[:80]
            else:
                if len(m.entities) < MAX_ENTITIES:
                    m.entities[name] = WorldEntity(
                        name=name,
                        status=str(e.get("status", "mentioned"))[:20],
                        notes=str(e.get("notes", ""))[:80],
                    )

        # Facts — deduplicate by exact string match
        existing_facts = set(m.facts)
        for fact in parsed.get("facts", [])[:3]:
            fact = str(fact).strip()[:100]
            if fact and fact not in existing_facts and len(m.facts) < MAX_FACTS:
                m.facts.append(fact)
                existing_facts.add(fact)

        # Constraints
        existing_constraints = set(m.constraints)
        for c in parsed.get("constraints", [])[:3]:
            c = str(c).strip()[:100]
            if c and c not in existing_constraints and len(m.constraints) < MAX_CONSTRAINTS:
                m.constraints.append(c)
                existing_constraints.add(c)

    # ── Management ────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear the world model (new project / new domain)."""
        self._model = WorldModel()
        if os.path.exists(WORLD_MODEL_PATH):
            os.remove(WORLD_MODEL_PATH)

    def stats(self) -> dict:
        m = self._model
        return {
            "domain":       m.domain,
            "entities":     len(m.entities),
            "facts":        len(m.facts),
            "constraints":  len(m.constraints),
            "turns_tracked": m.turn_count,
        }

    def dump(self) -> dict:
        """Return full world model as dict (for CLI/API inspection)."""
        m = self._model
        return {
            "domain":      m.domain,
            "entities":    {k: {"status": v.status, "notes": v.notes}
                           for k, v in m.entities.items()},
            "facts":       m.facts,
            "constraints": m.constraints,
        }
