# Benchmark Contract

This file is the **interface spec** the three benchmark workstreams build against in
parallel. Lock it first; then the harness (writer), the analysis (reader), and the
vLLM serving (env) can proceed independently without blocking each other.

There are two contracts:

1. **Trace schema** — the JSONL records the harness writes and the analysis reads.
2. **vLLM env contract** — how the app reaches the served model(s).

---

## 1. Trace schema (harness ↔ analysis interface)

A benchmark **run** produces exactly one JSONL file under `benchmark/results/`,
named `run-<modality>-<provider>-<timestamp>.jsonl` (e.g.
`run-coding-vllm-20260610T1830.jsonl`). One JSON object per line. Records are
appended in real time as the run proceeds, so a partial file is still parseable.

Every record has a `type` field. The reader dispatches on it. Unknown `type`s must
be ignored (forward-compatible). Time fields are seconds (float) unless suffixed
`_ms`. Token fields are integer counts.

### 1.1 `run_meta` — exactly one, first line

Describes the whole run. Written before any turn.

```json
{
  "type": "run_meta",
  "run_id": "coding-vllm-20260610T1830",
  "schema_version": 1,
  "modality": "coding",                  // "coding" | "system design"
  "provider": "vllm",                    // "bedrock" | "vllm" | "mock"
  "scenario": "coding_two_sum_arc",      // scenario file stem
  "orchestrator_model": "Qwen/Qwen3-14B",
  "evaluator_model": "Qwen/Qwen3-14B",
  "role": "Backend Engineer",
  "company": "Netflix",
  "eval_mode": "parallel",               // "parallel" | "sequential" (A/B knob)
  "started_at": "2026-06-10T18:30:00Z",  // ISO8601, wall clock (informational only)
  "git_sha": "01950b7",
  "notes": ""
}
```

`started_at` is informational; never use wall-clock subtraction across records for
latency — use the explicit `elapsed`/`*_ms` fields, which come from a monotonic clock.

### 1.2 `turn` — one per candidate→agent exchange

A "turn" is one full graph invocation: the candidate message goes in, the agent
runs (agent node → tools → agent → … → END), and control returns. `turn_index` is
0-based and increments across the whole session (it does **not** reset per question).

```json
{
  "type": "turn",
  "run_id": "coding-vllm-20260610T1830",
  "turn_index": 3,
  "question_index": 1,                   // bank index active when the turn ended (-1 if none)
  "candidate_chars": 412,                // length of the injected candidate message
  "e2e": 8.731,                          // seconds, monotonic: graph invoke start→return
  "n_agent_steps": 3,                    // agent-node executions this turn
  "n_tool_calls": 2,                     // tool invocations this turn
  "tools_called": ["start_question", "evaluate_answer"],
  "prompt_tokens": 5120,                 // summed over LLM calls in this turn (0 if unavailable)
  "completion_tokens": 248,
  "context_tokens_at_turn_start": 4096   // orchestrator prompt size entering the turn (proxy for context growth)
}
```

If a backend does not report token usage (mock; some vLLM configs), token fields
are `0`. The analysis must treat `0` as "unavailable," not "free."

### 1.3 `llm_call` — one per model invocation

Emitted by the callback handler for every orchestrator/evaluator call.

```json
{
  "type": "llm_call",
  "run_id": "coding-vllm-20260610T1830",
  "turn_index": 3,
  "role": "orchestrator",                // "orchestrator" | "evaluator"
  "node": "agent",                       // langgraph node, if known
  "elapsed": 2.104,                      // seconds, monotonic: request→response
  "ttft": 0.380,                         // seconds to first token (None/absent if not streamed)
  "prompt_tokens": 5120,
  "completion_tokens": 96,
  "decode_tps": 45.6                     // completion_tokens / (elapsed - ttft); absent if ttft unknown
}
```

**Prefill vs decode** (the coding-round hypothesis) is derived here:
`prefill ≈ ttft`, `decode ≈ elapsed - ttft`. When `ttft` is absent (non-streamed
backend), the analysis reports prefill/decode as unavailable for that call rather
than guessing.

### 1.4 `tool_call` — one per tool execution

Emitted around each ToolNode tool body (includes MCP + web search).

```json
{
  "type": "tool_call",
  "run_id": "coding-vllm-20260610T1830",
  "turn_index": 3,
  "tool": "get_problem",                 // tool name
  "kind": "mcp",                         // "flow" | "eval" | "web" | "mcp"
  "elapsed": 1.842                       // seconds, monotonic: tool body enter→return
}
```

`kind` lets the analysis isolate **retrieval latency** (`mcp` + `web`) from agent
bookkeeping (`flow`) and the swarm trigger (`eval`).

### 1.5 `swarm` — one per `evaluate_answer` call

The parallel evaluator swarm. Carries both the wall-clock (parallel) and the sum of
per-evaluator times (the sequential lower bound), so the analysis can compute the
parallel speedup without a separate sequential run.

```json
{
  "type": "swarm",
  "run_id": "coding-vllm-20260610T1830",
  "turn_index": 3,
  "dimensions": ["correctness", "complexity", "edge cases", "communication"],
  "wall_clock": 2.51,                    // seconds: asyncio.gather wall time (parallel)
  "sum_elapsed": 8.94,                   // sum of the 4 per-evaluator elapseds (sequential proxy)
  "per_evaluator": [                     // one entry per dimension, in completion order
    {"dimension": "correctness",  "elapsed": 2.10, "ok": true},
    {"dimension": "complexity",   "elapsed": 2.51, "ok": true},
    {"dimension": "edge cases",   "elapsed": 2.20, "ok": true},
    {"dimension": "communication","elapsed": 2.13, "ok": false}
  ]
}
```

`speedup = sum_elapsed / wall_clock` (ideal ≈ N=4; real is lower due to the
straggler — the slowest evaluator bounds `wall_clock`). `ok:false` means structured
output failed for that dimension (counts toward reliability, excluded from timing
aggregates if desired).

### 1.6 Derived metrics the analysis computes (not stored)

| Metric | From | Hypothesis it tests |
|---|---|---|
| prefill vs decode share | `llm_call.ttft` / `elapsed` | coding = prefill-bound as context grows |
| retrieval latency / turn | sum of `tool_call.elapsed` where `kind∈{mcp,web}` | coding round MCP blocking I/O |
| context growth curve | `turn.context_tokens_at_turn_start` vs `turn_index` | prefill grows each turn |
| swarm speedup | `swarm.sum_elapsed / swarm.wall_clock` | parallel dispatch benefit |
| orchestrator forward-pass share | orchestrator `llm_call.elapsed` / `turn.e2e` | system-design = orchestrator-bound |
| tokens/sec | `llm_call.decode_tps` | engine throughput |

---

## 2. vLLM env contract (serving ↔ app interface)

The app reaches vLLM through the existing `config.py` env vars — no code change to
switch backends. Serving owns these values; the harness reads them via `config.py`.
**Primary target is Cloud TPU** (the GCP credit is TPU-scoped); GPU is the fallback.

```bash
LLM_PROVIDER=vllm

# OpenAI-compatible base URL(s). One server serves both roles, so both point at the
# same host:port. (<HOST> = TPU VM external IP, or GPU VM IP on the fallback path.)
VLLM_BASE_URL=http://<HOST>:8000/v1
VLLM_ORCHESTRATOR_URL=http://<HOST>:8000/v1
VLLM_EVALUATOR_URL=http://<HOST>:8000/v1
VLLM_API_KEY=EMPTY

# Must match the id passed to `vllm serve` exactly.
#   TPU (primary):  Qwen/Qwen3-14B   (fits v5litepod-4, the 4-chip serving quota)
#   GPU (fallback): Qwen/Qwen3-14B   (L4)
ORCHESTRATOR_MODEL=Qwen/Qwen3-14B
EVALUATOR_MODEL=Qwen/Qwen3-14B
LLM_MAX_TOKENS=1024
```

### Serving-side flags the app depends on

The vLLM server **must** be started with these or the orchestrator's tool-calling
breaks (400 errors) and structured output is unreliable:

```
--enable-auto-tool-choice
--tool-call-parser hermes        # fallback: --tool-call-parser qwen3_xml (validate first)
--enable-prefix-caching          # static system prompt + rubric reuse KV cache (✅ on TPU)
--max-model-len 16384            # interview context + tool results outgrow 8192
--tensor-parallel-size 4         # TPU: = chips (v5litepod-4). GPU single-card: 1.
```

⚠️ **TPU caveat:** tool-calling is not on the vLLM TPU feature matrix and structured
decoding is marked "❓ Untested" there. `validate_vllm.py` is the gate that proves
both work before any run; if they don't, fall back to GPU (`infra/SETUP.md`). See
`infra/SETUP_TPU.md`.

`/metrics` (Prometheus) provides engine-level numbers
(`vllm:time_to_first_token_seconds`, cache hit rate, tokens/s) — confirmed on GPU,
**verify it's exposed on TPU**: `http://<HOST>:8000/metrics`.

### The M1 validation gate

Before any experiment run, `validate_vllm.py` must pass against the live server:
(a) a tool-call round-trip through the orchestrator model, and (b) a
`.with_structured_output(DimensionAssessment)` call through the evaluator model. If
(a) fails on `hermes`, retry with `qwen`; if (b) fails, switch the evaluator to
guided-JSON (`method="json_schema"`). See `benchmark/README.md`.
