# AeroMind Benchmarks

Three scripts. All run without Ollama unless you use `--live`.

## Scripts

### `benchmark.py` — full pipeline benchmark
Shows token counts, LLM call counts, and cost per query for every pipeline mode compared to alternatives.

```bash
python benchmarks/benchmark.py           # full report
python benchmarks/benchmark.py --cost    # cost projections only
python benchmarks/benchmark.py --json    # machine-readable output
python benchmarks/benchmark.py --live    # actually runs queries through Ollama
python benchmarks/benchmark.py --live --n 10  # run 10 live queries
```

### `cost_analysis.py` — GPU vs CPU, optimised vs naive
Directly answers: *"If a more powerful model was running on a GPU, how much have the optimisations saved?"*

```bash
python benchmarks/cost_analysis.py
```

## What the numbers mean

**Naive baseline**: the same query sent to a model with no pipeline optimisations.
Every query uses the maximum token budget, always runs all modules, never exits early,
never caches, never uses fast-path.

**AeroMind optimised**: what the actual pipeline does — fast-path intercepts ~25% of
queries at zero LLM cost, adaptive budgets cut output tokens by 40–80% on simple queries,
early-exit stops execution loops when coverage is sufficient, cache eliminates repeated work.

## Summary findings

| Setup | $/query (mixed workload) | vs GPT-4o |
|---|---|---|
| AeroMind on CPU (current) | ~$0.000002 | ~3,500× cheaper |
| AeroMind on RTX 4090, 7B model | ~$0.000031 | ~200× cheaper |
| AeroMind on H100, 7B model | ~$0.000054 | ~130× cheaper |
| Naive H100, 7B model (no opt) | ~$0.000200 | ~35× cheaper |
| GPT-4o mini | ~$0.000225 | ~30× cheaper |
| GPT-4o | ~$0.007000 | baseline |

The optimisations save 50–75% of inference cost **regardless of hardware**.
At 1M queries on a rented H100, the pipeline saves ~$150–$5,000 vs running naively.

## Hardware context

| Hardware | $/hr | Model | Tokens/sec |
|---|---|---|---|
| Your CPU (current) | ~$0.008 | Qwen2.5 1.5B | ~8 |
| RTX 4090 (rental) | ~$0.40 | Qwen2.5 7B | ~80 |
| H100 SXM (rental) | ~$2.50 | Qwen2.5 7B | ~350 |
| H100 SXM (rental) | ~$2.50 | Qwen2.5 14B | ~180 |
| 2× H100 (rental) | ~$5.00 | Qwen2.5 72B | ~40 |
