# Contributing to AeroMind

AeroMind is a research prototype. Contributions that advance the core thesis —
**architectural intelligence over parameter scale** — are welcome.

---

## What We're Looking For

- New cognitive modules (reasoning strategies, memory systems, planning algorithms)
- Speed improvements that don't reduce answer quality
- Better prompts for internal sub-calls
- Research experiments and ablation studies
- Bug fixes and robustness improvements
- Documentation improvements

## What Doesn't Fit

- Adding cloud API dependencies (OpenAI, Anthropic, etc.) — AeroMind runs locally
- Increasing model parameter count as the primary improvement mechanism
- Features unrelated to the cognitive architecture research goals

---

## Getting Started

```bash
git clone https://github.com/your-username/AeroMind.git
cd AeroMind
python -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
ollama pull qwen2.5:1.5b
```

---

## Project Conventions

**Module structure** — each new feature belongs in its natural package:
- Cognitive logic → `cognition/`
- Memory systems → `memory/`
- External tool integrations → `tools/`
- Inference/model layer → `core/`
- API endpoints → `api/`
- Constants → `config/settings.py`

**LLM calls** — always use `think_silent()` for internal sub-tasks (router, planner, reasoner, critic, etc.) and `think_fast()` only for the final user-visible answer. This keeps terminal output clean and benefits from the inference cache.

**Prompt discipline** — keep internal prompts as short as possible. The 1.5B model works best with direct, specific instructions under ~300 tokens. Verbose prompts waste compute and hurt quality.

**No breaking changes to `main.py`** without updating `api/server.py` to match.

**Settings first** — any new constant goes in `config/settings.py`, not hardcoded.

---

## Submitting Changes

1. Fork the repo and create a feature branch: `git checkout -b feature/my-module`
2. Make your changes with clear, focused commits
3. Make sure `python main.py` still runs (or describe why the change is experimental)
4. Open a pull request with:
   - What the change does
   - How it relates to the research goals
   - Any performance impact (LLM calls added/saved, latency change)
   - Known limitations

---

## Adding a New Cognitive Module

A minimal new module looks like this:

```python
# cognition/my_module.py
from core.brain import think_silent

def my_function(task: str) -> str:
    return think_silent(
        f"Your concise prompt here.\nTask: {task}\nOutput:",
        level="internal",
    )
```

Then:
1. Add it to `cognition/__init__.py`
2. Import and wire it into `main.py` at the appropriate pipeline stage
3. Add the equivalent call to `api/server.py`
4. Document it in `README.md` architecture table
5. Add it to `NEXT_FEATURES.md` (mark as ✅ if complete)

---

## Research Ideas

See [NEXT_FEATURES.md](NEXT_FEATURES.md) for the full roadmap.
Tier 3 items are open research questions — no clear implementation yet.
If you have ideas, open an issue to discuss before building.

---

## Code of Conduct

Be respectful. Focus on ideas and technical merit.
This is a research project — not everything will work, and that's fine.
