"""
monitor.py — AeroMind Live Dashboard

Shows real-time stats without running inference:
  - Cache hit rates (exact + semantic)
  - Average turn latency (from session log)
  - Vector memory size
  - Knowledge graph size
  - Sparse activation stats
  - Adaptive depth stats
  - World model summary
  - Recent session history

Usage:
  python monitor.py            # single snapshot
  python monitor.py --watch    # refresh every 3s (Ctrl+C to exit)
  python monitor.py --json     # output as JSON (for scripts/dashboards)
"""

import argparse
import json
import os
import sys
import time


# ── ANSI helpers (works without importing cli.py) ─────────────────────────────

def _bold(s):  return f"\033[1m{s}\033[0m"
def _cyan(s):  return f"\033[36m{s}\033[0m"
def _green(s): return f"\033[32m{s}\033[0m"
def _yellow(s):return f"\033[33m{s}\033[0m"
def _dim(s):   return f"\033[2m{s}\033[0m"
def _red(s):   return f"\033[31m{s}\033[0m"

_TTY = sys.stdout.isatty()

def c(fn, s): return fn(s) if _TTY else s


# ── Data collection ───────────────────────────────────────────────────────────

def _read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def _read_jsonl_tail(path: str, n: int = 50) -> list[dict]:
    if not os.path.exists(path):
        return []
    lines = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        lines.append(json.loads(line))
                    except Exception:
                        pass
    except Exception:
        pass
    return lines[-n:]


def collect_stats() -> dict:
    stats = {}

    # ── Session log: latency + retry rate ─────────────────────────────────────
    log_entries = _read_jsonl_tail("logs/session_log.jsonl", 100)
    stats["total_turns"] = len(log_entries)
    retry_count = sum(1 for e in log_entries if e.get("retry", False))
    stats["retry_rate"] = (
        round(retry_count / len(log_entries) * 100, 1) if log_entries else 0
    )

    # Category breakdown
    from collections import Counter
    cats = Counter(e.get("cat", "unknown") for e in log_entries)
    stats["category_dist"] = dict(cats.most_common())

    # ── Sparse activation ──────────────────────────────────────────────────────
    sparse_data = _read_json("data/sparse_stats.json", {})
    stats["sparse"] = {}
    for cat, modules in sparse_data.items():
        stats["sparse"][cat] = {}
        for mod, s in modules.items():
            delta = round(s.get("on_conf", 70) - s.get("off_conf", 70), 2)
            stats["sparse"][cat][mod] = {
                "delta": delta,
                "skip":  delta <= -0.02 and s.get("n_on", 0) >= 2,
                "n":     s.get("n_on", 0) + s.get("n_off", 0),
            }

    # ── Adaptive depth ─────────────────────────────────────────────────────────
    depth_data = _read_json("data/adaptive_depth.json", {})
    stats["adaptive_depth"] = {}
    for cat, buckets in depth_data.items():
        stats["adaptive_depth"][cat] = {}
        for bucket, s in buckets.items():
            stats["adaptive_depth"][cat][bucket] = {
                "avg_steps":  round(s.get("avg_steps", 3), 2),
                "avg_conf":   round(s.get("avg_conf", 70), 1),
                "n":          s.get("n", 0),
                "skip_plan":  s.get("skip_plan", False),
            }

    # ── Draft-refine (from session log) ───────────────────────────────────────
    draft_counts = Counter(
        e.get("draft_mode", "full")
        for e in log_entries
        if "draft_mode" in e
    )
    stats["draft_modes"] = dict(draft_counts)

    # ── World model ────────────────────────────────────────────────────────────
    wm_data = _read_json("data/world_model.json", {})
    stats["world_model"] = {
        "domain":      wm_data.get("domain", ""),
        "entities":    len(wm_data.get("entities", {})),
        "facts":       len(wm_data.get("facts", [])),
        "constraints": len(wm_data.get("constraints", [])),
        "turns":       wm_data.get("turn_count", 0),
    }

    # ── Knowledge graph ────────────────────────────────────────────────────────
    kg_data = _read_json("data/knowledge_graph.json", {"nodes": [], "edges": []})
    stats["knowledge_graph"] = {
        "nodes": len(kg_data.get("nodes", [])),
        "edges": len(kg_data.get("edges", [])),
    }

    # ── Vector memory (ChromaDB SQLite size) ──────────────────────────────────
    sqlite_path = "data/vector_db/chroma.sqlite3"
    if os.path.exists(sqlite_path):
        size_bytes = os.path.getsize(sqlite_path)
        stats["vector_db_size_kb"] = round(size_bytes / 1024, 1)
    else:
        stats["vector_db_size_kb"] = 0

    # ── Session identity ───────────────────────────────────────────────────────
    sessions = _read_jsonl_tail("data/sessions.json", 10)
    stats["sessions"] = {
        "total": len(sessions),
        "recent": sessions[-3:] if sessions else [],
    }

    return stats


# ── Rendering ─────────────────────────────────────────────────────────────────

def _bar(value: float, max_val: float = 100, width: int = 20) -> str:
    filled = int((value / max_val) * width) if max_val else 0
    return "█" * filled + "░" * (width - filled)


def _delta_color(delta: float) -> str:
    if delta > 0.05:  return c(_green, f"+{delta:+.2f}")
    if delta < -0.02: return c(_red,   f"{delta:+.2f}")
    return c(_dim,    f"{delta:+.2f}")


def render(stats: dict) -> str:
    lines = []

    # Header
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    lines.append(c(_bold, c(_cyan, f"  ╔══ AeroMind Monitor ══ {ts} ══╗")))
    lines.append("")

    # Overview
    lines.append(c(_bold, "  ── Overview ──────────────────────────────"))
    lines.append(f"  Turns logged:    {stats['total_turns']}")
    lines.append(f"  Retry rate:      {stats['retry_rate']}%")
    lines.append(f"  Vector DB:       {stats['vector_db_size_kb']} KB")
    lines.append(f"  KG nodes/edges:  {stats['knowledge_graph']['nodes']} / {stats['knowledge_graph']['edges']}")
    lines.append(f"  Sessions:        {stats['sessions']['total']}")
    lines.append("")

    # Category distribution
    if stats["category_dist"]:
        lines.append(c(_bold, "  ── Category Distribution (last 100 turns) ──"))
        total = sum(stats["category_dist"].values()) or 1
        for cat, n in stats["category_dist"].items():
            pct = n / total * 100
            bar = _bar(pct, 100, 15)
            lines.append(f"  {cat:<12} {bar} {n:>3}  ({pct:.0f}%)")
        lines.append("")

    # World model
    wm = stats["world_model"]
    if wm["entities"] or wm["facts"]:
        lines.append(c(_bold, "  ── World Model ──────────────────────────────"))
        if wm["domain"]:
            lines.append(f"  Domain:       {wm['domain']}")
        lines.append(f"  Entities:     {wm['entities']}")
        lines.append(f"  Facts:        {wm['facts']}")
        lines.append(f"  Constraints:  {wm['constraints']}")
        lines.append(f"  Turns tracked:{wm['turns']}")
        lines.append("")

    # Sparse activation
    if stats["sparse"]:
        lines.append(c(_bold, "  ── Sparse Activation (module delta per category) ──"))
        for cat, modules in stats["sparse"].items():
            parts = []
            for mod, s in modules.items():
                skip_marker = c(_red, "✗") if s["skip"] else c(_green, "✓")
                parts.append(f"{mod}:{_delta_color(s['delta'])}({skip_marker}n={s['n']})")
            lines.append(f"  {cat:<12} " + "  ".join(parts))
        lines.append("")

    # Adaptive depth
    if stats["adaptive_depth"]:
        lines.append(c(_bold, "  ── Adaptive Depth (avg steps used per complexity) ──"))
        for cat, buckets in stats["adaptive_depth"].items():
            bucket_strs = []
            for bucket, s in buckets.items():
                skip = c(_yellow, "no-plan") if s["skip_plan"] else f"~{s['avg_steps']}steps"
                bucket_strs.append(f"{bucket}:{skip}(conf={s['avg_conf']},n={s['n']})")
            lines.append(f"  {cat:<12} " + "  ".join(bucket_strs))
        lines.append("")

    # Recent sessions
    if stats["sessions"]["recent"]:
        lines.append(c(_bold, "  ── Recent Sessions ──────────────────────────"))
        for s in stats["sessions"]["recent"]:
            lines.append(
                f"  {s.get('started_at','?')[:10]}  "
                f"turns={s.get('turns','?')}  "
                f"conf={s.get('avg_confidence','?')}  "
                f"cat={s.get('dominant_category','?')}"
            )
        lines.append("")

    return "\n".join(lines)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AeroMind monitor")
    parser.add_argument("--watch", action="store_true", help="Refresh every 3s")
    parser.add_argument("--json",  action="store_true", help="Output as JSON")
    parser.add_argument("--interval", type=float, default=3.0, help="Watch interval (seconds)")
    args = parser.parse_args()

    if args.json:
        print(json.dumps(collect_stats(), indent=2))
        return

    if args.watch:
        try:
            while True:
                # Clear terminal
                print("\033[2J\033[H", end="")
                stats = collect_stats()
                print(render(stats))
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nMonitor stopped.")
    else:
        stats = collect_stats()
        print(render(stats))


if __name__ == "__main__":
    main()
