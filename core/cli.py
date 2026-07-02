"""
core/cli.py — Modern Terminal UI for AeroMind (v0.6)
"""

import sys
import time
import threading

# ── ANSI codes (auto-disabled when stdout is not a TTY) ───────────────────────
_TTY = sys.stdout.isatty()

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text

def bold(t: str) -> str:    return _c("1", t)
def dim(t: str) -> str:     return _c("2", t)
def cyan(t: str) -> str:    return _c("96", t)
def green(t: str) -> str:   return _c("92", t)
def yellow(t: str) -> str:  return _c("93", t)
def red(t: str) -> str:     return _c("91", t)
def grey(t: str) -> str:    return _c("90", t)

# ── Phase timing ──────────────────────────────────────────────────────────────

_phase_start: float = 0.0

def phase(label: str) -> None:
    global _phase_start
    now = time.monotonic()
    elapsed = (now - _phase_start) * 1000 if _phase_start > 0 else 0
    
    # Cleaned header spacing
    time_str = grey(f"{int(elapsed)}ms") if _phase_start > 0 else ""
    print(f"\n{cyan('●')} {bold(label.upper())} {time_str}")
    _phase_start = now

def phase_done(detail: str = "") -> None:
    if detail: print(f"  {grey('└─')} {detail}")

def info(msg: str) -> None:    print(f"  {grey('│')} {msg}")
def success(msg: str) -> None: print(f"  {green('✓')} {msg}")
def warn(msg: str) -> None:    print(f"  {yellow('⚠')} {msg}")
def error(msg: str) -> None:   print(f"  {red('✗')} {msg}")

# ── Spinner ───────────────────────────────────────────────────────────────────

class Spinner:
    def __init__(self, label: str = ""):
        self.label = label
        self._stop = threading.Event()
        self._thread = None

    def _spin(self) -> None:
        frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        i = 0
        while not self._stop.is_set():
            sys.stdout.write(f"\r  {cyan(frames[i % len(frames)])} {grey(self.label)}")
            sys.stdout.flush()
            time.sleep(0.08)
            i += 1

    def __enter__(self):
        if _TTY:
            self._stop.clear()
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread: self._thread.join()
        sys.stdout.write("\r" + " " * (len(self.label) + 10) + "\r")

# ── Dashboard & Display ───────────────────────────────────────────────────────

def answer_header() -> None:
    print(f"\n{cyan('───')} {bold('RESPONSE')} {cyan('────────────────────────────')}")

def answer_footer(category, level, budget, retried, cache_stats, turn_ms) -> None:
    """Elevated metrics dashboard with aligned table-like layout."""
    print(f"\n{grey('─' * 50)}")
    
    # Cleaned metrics
    m = [
        (f"CAT", category), (f"LVL", level), (f"BUDGET", f"{budget}tok"),
        (f"TIME", f"{turn_ms}ms"), (f"RETRY", "YES" if retried else "NO"),
        (f"CACHE", f"{cache_stats.get('exact_hits',0)}|{cache_stats.get('sem_hits',0)}"),
        (f"LLM", cache_stats.get('calls', 0))
    ]
    
    # Display in compact rows
    for i in range(0, len(m), 4):
        row = "  ".join([f"{grey(k)} {v}" for k, v in m[i:i+4]])
        print(f"  {row}")

def divider() -> None: print(f"{grey('·' * 50)}")

BANNER = f"""
{cyan('┌' + '─'*46 + '┐')}
{cyan('│')} {bold('AeroMind v0.6'.center(44))} {cyan('│')}
{cyan('│')} {dim('Local Cognitive Architecture').center(44)} {cyan('│')}
{cyan('├' + '─'*46 + '┤')}
{cyan('│')} {green('✦')} {bold('Engine'):<37} {cyan('│')}
{cyan('│')}   Router/Cache/Planner/Critic/Budget    {cyan('│')}
{cyan('└' + '─'*46 + '┘')}
"""