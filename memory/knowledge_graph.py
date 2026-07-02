"""
memory/knowledge_graph.py — Structured concept graph.

Instead of storing everything as a raw text blob, this module extracts
concepts and relationships from each answer and stores them as a directed
graph (nodes = concepts, edges = relationships).

At recall time, it returns the subgraph around a query concept — giving
the reasoner structured knowledge rather than fuzzy vector neighbours.

Storage: persisted as JSON so no extra DB is needed.
Graph layer: networkx DiGraph.
"""

import json
import os
import re
import networkx as nx
from core.brain import think_silent
from config.settings import LOG_DIR

GRAPH_PATH = os.path.join("data", "knowledge_graph.json")


class KnowledgeGraph:

    def __init__(self):
        self.graph: nx.DiGraph = nx.DiGraph()
        self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> None:
        if not os.path.exists(GRAPH_PATH):
            return
        with open(GRAPH_PATH, "r") as f:
            data = json.load(f)
        for node in data.get("nodes", []):
            self.graph.add_node(node["id"], **node.get("attrs", {}))
        for edge in data.get("edges", []):
            self.graph.add_edge(edge["src"], edge["dst"], relation=edge.get("relation", "relates_to"))

    def _save(self) -> None:
        data = {
            "nodes": [
                {"id": n, "attrs": dict(self.graph.nodes[n])}
                for n in self.graph.nodes
            ],
            "edges": [
                {"src": u, "dst": v, "relation": self.graph.edges[u, v].get("relation", "relates_to")}
                for u, v in self.graph.edges
            ],
        }
        os.makedirs(os.path.dirname(GRAPH_PATH), exist_ok=True)
        with open(GRAPH_PATH, "w") as f:
            json.dump(data, f, indent=2)

    # ── Extraction ────────────────────────────────────────────────────────────

    def _extract_triples(self, text: str) -> list[tuple[str, str, str]]:
        """Ask the LLM to pull (subject, relation, object) triples from text."""
        from config.settings import KG_EXTRACT_MAX_CHARS
        
        # Cap to sweet-spot length for 1.5B model
        snippet = text[:KG_EXTRACT_MAX_CHARS]
        
        raw = think_silent(f"""Extract knowledge triples from this text.
Format: subject | relation | object
Rules: Max 8 triples. Lowercase. Short phrases. Technical facts only.
Text: {snippet}
Triples:""")

        triples = []
        for line in raw.strip().splitlines():
            parts = [p.strip().lower() for p in line.split("|")]
            if len(parts) == 3 and all(parts):
                triples.append((parts[0], parts[1], parts[2]))
        return triples

    # ── Public API ────────────────────────────────────────────────────────────

    def learn(self, text: str) -> int:
        """
        Extract triples from text and add them to the graph.
        Returns the number of new edges added.
        Skips extraction for short answers — nothing graph-worthy to extract.
        """
        # Short answers rarely contain structured knowledge worth graphing.
        # 120 chars ≈ a one-sentence reply — not worth an LLM extraction call.
        if len(text.strip()) < 120:
            return 0
        triples = self._extract_triples(text)
        added = 0
        for subj, rel, obj in triples:
            if not self.graph.has_node(subj):
                self.graph.add_node(subj)
            if not self.graph.has_node(obj):
                self.graph.add_node(obj)
            if not self.graph.has_edge(subj, obj):
                self.graph.add_edge(subj, obj, relation=rel)
                added += 1
        if added:
            self._save()
        return added

    def query(self, concept: str, depth: int = 2) -> str:
        """
        Return a human-readable subgraph around `concept`.
        Traverses `depth` hops in both directions.
        """
        concept = concept.lower().strip()

        # Fuzzy match: find node whose name contains the query word
        candidates = [n for n in self.graph.nodes if concept in n or n in concept]
        if not candidates:
            return ""

        # Gather neighbourhood
        subgraph_nodes: set[str] = set()
        for c in candidates:
            subgraph_nodes.add(c)
            # outgoing hops
            for _ in range(depth):
                new = set()
                for n in list(subgraph_nodes):
                    new.update(self.graph.successors(n))
                    new.update(self.graph.predecessors(n))
                subgraph_nodes.update(new)

        # Format as readable triples
        lines = []
        for u, v, data in self.graph.edges(data=True):
            if u in subgraph_nodes or v in subgraph_nodes:
                lines.append(f"{u} → [{data.get('relation','?')}] → {v}")

        return "\n".join(lines) if lines else ""

    def stats(self) -> dict:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
        }
