# Benchmark harness

The systems-characterization half of the project: measure application-level latency
and engine-level throughput, and test the **modality-bottleneck hypothesis** (coding
rounds are retrieval/context-bound; system-design rounds are orchestrator-bound).

## Layout

| File | Role |
|---|---|
| `CONTRACT.md` | The trace schema + vLLM env contract. **Read this first.** |
| `trace.py` | `TraceWriter` — append-only JSONL emitter. |
| `callbacks.py` | `BenchmarkCallback` — LangChain handler capturing per-call timing + tokens. |
| `runner.py` | Headless scenario runner (drives the graph, no Streamlit). |
| `scenarios/*.yaml` | Scripted interviews (canned candidate answers) to replay. |
| `analysis.py` | Load traces → derived metrics + plots. |
| `synth.py` | Synthetic (illustrative, not measured) traces for building/validating analysis. |
| `results/` | Output JSONL traces (one file per run). |
| `figures/` | Output plots + `summary.json`. |

## Quick start (free, no backend)

```bash
# 1. Prove the analysis pipeline on synthetic, hypothesis-shaped data:
python -m benchmark.synth --outdir benchmark/results
python -m benchmark.analysis --indir benchmark/results --outdir benchmark/figures

# 2. Prove the runner plumbing against the mock provider (no tokens/tools):
LLM_PROVIDER=mock python -m benchmark.runner benchmark/scenarios/coding_two_sum.yaml
```

> The **mock** provider can't exercise tool-calling, tokens, or TTFT — it only
> validates plumbing. Synthetic traces (`synth.py`) stand in for realistic shapes
> until a real backend is wired. Every synthetic run is tagged `provider:
> "synthetic"` so it's never mistaken for a measurement.

## Real run (the actual paper data)

```bash
# 0. Bring up vLLM on GCP: TPU primary (infra/SETUP_TPU.md, Qwen3-14B on v5litepod-4),
#    GPU fallback (infra/SETUP.md). Point .env at it (LLM_PROVIDER=vllm).
# 1. Gate: confirm the served model can do what the graph needs.
#    (On TPU this is critical — tool-calling + structured output are unvalidated there.)
python validate_vllm.py
# 2. Run each modality (parallel + a sequential A/B for the swarm-speedup story):
python -m benchmark.runner benchmark/scenarios/coding_two_sum.yaml
python -m benchmark.runner benchmark/scenarios/sysdesign_url_shortener.yaml
python -m benchmark.runner benchmark/scenarios/coding_two_sum.yaml --eval-mode sequential
# 3. Analyze everything:
python -m benchmark.analysis --indir benchmark/results --outdir benchmark/figures
```

Coding runs begin with a **retrieval microbenchmark**: they time a direct
`get_problem` MCP fetch per question and emit `mcp` tool_call records. This is
intentional. The orchestrator does not reliably choose to call the optional tool, so
retrieval latency is measured directly rather than left to the agent. See
[../REPRODUCE.md](../REPRODUCE.md) for the full end-to-end procedure.

## What each figure shows

- **fig_latency_breakdown** — per-modality e2e split (orchestrator vs retrieval vs
  swarm). Coding should carry a visible retrieval slice; system-design shouldn't.
- **fig_prefill_decode** — prefill (TTFT) vs decode share of orchestrator time.
  Requires a streaming backend (vLLM); shows "n/a" otherwise.
- **fig_swarm_speedup** — parallel wall-clock vs the sequential sum, annotated with
  the speedup (ideal ≈ 4×, real lower due to the straggler).
- **fig_context_growth** — orchestrator prompt tokens vs turn index; the slope is
  the per-turn prefill tax that the KV-cache-reuse optimization targets.

## Engine-level metrics (vLLM only)

`validate_vllm.py` and the runner capture client-side timing. For server-side
throughput / cache hit rate, scrape vLLM's Prometheus endpoint during a run:

```bash
curl http://<VM_EXTERNAL_IP>:8000/metrics | grep -E 'time_to_first_token|prefix_cache|generation_tokens'
```
