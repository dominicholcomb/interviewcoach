# InterviewCoach: Characterizing and Optimizing a Multi-Modal Orchestrator–Swarm Interview Agent

Alan Zheng (zalan), Ali Egal (aegal), Dominic Holcomb (holcombd)
*Systems for ML — Mini Project*

> **Status:** scaffold. Sections marked `[TODO: measured]` need numbers from the
> live GCP vLLM run (`benchmark/` harness → `benchmark/figures/summary.json`).
> Data-independent sections are drafted. Target: ~6 pages, double-column.

---

## Abstract

We build, characterize, and optimize **InterviewCoach**, an agentic mock-interview
application that conducts technical interviews in two modalities — algorithmic
*coding* rounds and *system-design* rounds — using an **orchestrator–subagent**
design pattern with dynamic routing. A single orchestrator LLM runs the session and,
after each answer, dispatches a **parallel swarm of four single-dimension evaluator
sub-agents** whose structured rubric scores it synthesizes into feedback. Our central
finding is that **the primary system bottleneck differs by modality**: coding rounds
are dominated by tool-retrieval latency and growing-context prefill, while
system-design rounds are dominated by orchestrator forward-pass latency. We quantify
each regime on vLLM-served Qwen3-14B and analyze four optimizations — parallel
sub-agent dispatch, asynchronous tool calls, KV-cache reuse of the static prompt, and
model routing. `[TODO: measured]` headline numbers.

## 1. Introduction

Agentic applications differ from single-shot LLM calls: they reason over a growing
context, call tools, and make control-flow decisions across many turns. These
properties create systems behavior — variable prefill cost, blocking I/O, fan-out
concurrency — that a single latency number cannot capture. We study this behavior in
a realistic agent and ask: *where does the time go, and does it go to the same place
regardless of what the agent is doing?*

InterviewCoach is a good vehicle because it runs **two structurally different
workloads through one codebase**. The coding modality grounds itself in external
retrieval (a LeetCode MCP server); the system-design modality reasons from parametric
knowledge and synthesizes long evaluator outputs. The shared orchestrator–swarm
machinery lets us hold the architecture fixed and vary only the workload.

**Contributions.**
1. An orchestrator–swarm agent with dynamic per-modality routing, built on LangGraph
   and served by vLLM (§3).
2. A trace-based benchmarking harness that attributes end-to-end latency to
   orchestrator inference, tool retrieval, and the evaluator swarm, plus
   prefill/decode and token accounting (§4).
3. Evidence that the dominant bottleneck is **modality-dependent**, and a quantified
   analysis of four optimization opportunities (§5–6).

## 2. Background and Design Pattern

**Orchestrator–subagent with dynamic routing.** A central orchestrator owns session
state and decides, per turn, whether to pose a question, probe, evaluate, or close.
Evaluation fans out to a *swarm*: four sub-agents that each score one rubric
dimension independently and in parallel, after which the orchestrator synthesizes
their structured outputs. Routing is by modality — the coding swarm scores
correctness / complexity / edge-cases / communication; the design swarm scores
scalability / data-modeling / failure-modes / trade-offs.

This pattern is a deliberate alternative to a single monolithic evaluator: it
exposes **fan-out concurrency** (a systems lever) and isolates each judgment
(a quality lever). It is also a natural fit for the course's interest in how a design
pattern's structure shows up in its performance profile.

## 3. System Design

### 3.1 Architecture

```
              ┌─────────────────────────────────────────────┐
  candidate ─▶│  Orchestrator (ReAct agent, LangGraph)       │
              │   agent node ⇄ ToolNode, checkpointer        │
              └──────┬───────────────────────────┬───────────┘
                     │ flow/retrieval tools       │ evaluate_answer
                     ▼                            ▼
         ┌───────────────────────┐   ┌──────────────────────────────┐
         │ LeetCode MCP (coding)  │   │ Evaluator swarm (asyncio.gather)│
         │ web search (design)    │   │  4 single-dimension sub-agents  │
         └───────────────────────┘   └──────────────────────────────┘
```

The orchestrator is a tool-calling ReAct loop (`agent → tools → agent → … → END`)
with a checkpointer persisting interview state per thread. Tools mutate state via
`Command(update=...)`. The `evaluate_answer` tool triggers the swarm; each evaluator
produces a Pydantic-validated `DimensionAssessment` via structured output.

### 3.2 Model serving

Both roles are served by **vLLM** (OpenAI-compatible) on a single **Google Cloud TPU
v5litepod-4** (4 v5e chips, 64 GB HBM) running **Qwen3-14B** with tensor-parallel=4.
TPU is the deployment target because the project's GCP credit is TPU-scoped, which
also realigns with the original proposal (vLLM on Cloud TPUs); the accelerator size
follows the project's 4-chip TPU serving quota. The orchestrator and evaluators never
generate simultaneously (evaluators run inside a tool step while the orchestrator
awaits the result), so one model instance serves both roles, simplifying deployment
and maximizing KV-cache reuse of the shared system prompt.
The serving flags (`--enable-auto-tool-choice`, `--tool-call-parser`,
`--enable-prefix-caching`, `--max-model-len 16384`) are required for tool calling,
structured output, and prefix-cache measurement; see `infra/SETUP_TPU.md` and
`benchmark/CONTRACT.md` §2.

**TPU capability caveat.** On vLLM's TPU backend (the `tpu-inference` plugin), tool
calling is not on the published feature matrix and structured decoding is marked
untested, whereas prefix caching is supported. We therefore gate every run on
`validate_vllm.py`, which confirms a tool-call round-trip and a schema-valid
structured-output call against the live server before experiments proceed; the GPU
build (where both features are fully supported) is retained as a fallback.

A provider switch (`config.py`) abstracts the backend, so the identical agent runs on
AWS Bedrock (Claude, development) or vLLM (Qwen, deployment) with no code change;
structured output is coerced per-backend (`models.structured_method`).

### 3.3 Scope control

To isolate multi-agent performance from open-ended generation, questions are drawn
from fixed banks (coding: Two Sum, Valid Parentheses, Merge Intervals; design: URL
shortener, rate limiter, news feed).

## 4. Methodology

### 4.1 Harness

We replay **scripted interview scenarios** (`benchmark/scenarios/*.yaml`) — fixed
candidate answers and follow-ups — against the graph headlessly, with no UI, so runs
are deterministic and comparable. A LangChain callback (`benchmark/callbacks.py`)
records, per LLM call: monotonic latency, time-to-first-token (prefill proxy), and
prompt/completion tokens; per tool call: latency and a category (MCP / web / flow /
eval); and per swarm: parallel wall-clock plus the sum of per-evaluator times (the
sequential lower bound). Records are written as typed JSONL (schema in
`benchmark/CONTRACT.md`).

### 4.2 Metrics

| Metric | Definition |
|---|---|
| End-to-end turn latency | graph invocation start → return |
| Prefill / decode | TTFT vs (elapsed − TTFT) of orchestrator calls |
| Retrieval latency | Σ tool time where kind ∈ {MCP, web} |
| Swarm speedup | Σ per-evaluator time ÷ parallel wall-clock |
| Context growth | orchestrator prompt tokens vs turn index |
| Throughput | completion tokens ÷ decode time (tok/s) |

### 4.3 Experiments

(E1) Coding round, parallel swarm. (E2) System-design round, parallel swarm.
(E3) Coding round, **sequential** swarm (`--eval-mode sequential`) for the dispatch
A/B. Engine-level throughput / prefix-cache hit rate scraped from vLLM `/metrics`.
`[TODO: measured]` runs.

## 5. Results

> All numbers below are `[TODO: measured]` from `benchmark/figures/summary.json`.
> The figures referenced are produced by `benchmark/analysis.py`.

### 5.1 The bottleneck is modality-dependent (main result)

`[TODO: measured]` — from `fig_latency_breakdown`: report orchestrator vs retrieval
vs swarm share for each modality. Hypothesis: coding shows a non-trivial retrieval
slice (LeetCode MCP) and a rising prefill curve; system-design shows orchestrator
inference dominating with negligible retrieval.

### 5.2 Context growth and prefill

`[TODO: measured]` — from `fig_context_growth` + `fig_prefill_decode`: prompt tokens
per turn and the prefill share of orchestrator time; the slope is the per-turn
prefill tax.

### 5.3 Parallel swarm dispatch

`[TODO: measured]` — from `fig_swarm_speedup`: measured speedup of parallel vs
sequential evaluator dispatch (expected approaching 4×, bounded by the slowest
evaluator).

### 5.4 Throughput

`[TODO: measured]` — decode tok/s and any prefix-cache hit rate from `/metrics`.

## 6. Optimization Analysis

1. **Parallel sub-agent dispatch.** Implemented (`asyncio.gather`); §5.3 quantifies
   the win. The residual gap from the 4× ideal is the straggler — the slowest of the
   four evaluators bounds the wall-clock. `[TODO: measured]` straggler share.
2. **Asynchronous / non-blocking tool calls.** The LeetCode MCP fetch is blocking I/O
   before evaluation. Coding-round retrieval latency (§5.1) bounds the achievable win
   from overlapping retrieval with orchestrator processing. `[TODO: measured]`.
3. **KV-cache reuse.** The system prompt + rubric are static across turns; with
   `--enable-prefix-caching` the shared prefix should be served from cache, cutting
   prefill. The §5.2 context-growth slope is what this targets. `[TODO: measured]`
   cache hit rate.
4. **Model routing.** Trivial orchestrator turns (acknowledgements, reading a
   question) could route to a smaller model, reserving the larger model for routing
   and synthesis. We analyze the fraction of turns that are "trivial" as the ceiling
   on this win. `[TODO: measured]`.

## 7. Threats to Validity

Scripted answers are fixed, so quality is not evaluated, only systems behavior.
Single-accelerator, single-concurrent-session runs; multi-tenant batching would
change the throughput picture. A single Qwen3-14B instance serves both roles rather
than the proposal's separate Qwen3-30B orchestrator + Mistral-Small evaluators, due
to time and TPU serving-quota constraints; the modality-bottleneck argument is
model-size-independent but absolute latencies are not. TPU graph-compilation and the
maturity of tool-calling/structured decoding on the TPU backend also affect absolute
numbers relative to a GPU deployment.

## 8. Conclusion

`[TODO: measured]` — restate the modality-dependent bottleneck finding with numbers
and the highest-leverage optimization per modality.

## References

`[TODO]` — LangGraph, vLLM (Kwon et al., SOSP'23, PagedAttention), Qwen3, the agentic
design-pattern course materials, relevant retrieval/serving citations.
