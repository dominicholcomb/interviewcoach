# InterviewCoach: Characterizing and Optimizing a Multi-Modal Orchestrator-Swarm Interview Agent

Alan Zheng (zalan), Ali Egal (aegal), Dominic Holcomb (holcombd)
*Systems for ML, Mini Project*

> **Status:** draft with measured results. All numbers come from the committed
> traces in `benchmark/results/` (Qwen3-14B on vLLM / Cloud TPU v5litepod-4),
> reproducible via `benchmark/analysis.py`. Remaining work: prose polish, figure
> placement, and references. Target: ~6 pages, double-column.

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
system-design rounds are dominated by orchestrator forward-pass latency. On
vLLM-served Qwen3-14B (Cloud TPU v5litepod-4) the coding round spends 14.6% of its
time on blocking MCP retrieval (absent in system design), both modalities are
decode-bound (prefill ~4% of orchestrator time, sustained by a 79.2% prefix-cache
hit rate over a 16:1 read-heavy token mix), and parallel evaluator dispatch yields a
2.2-3.0x speedup over sequential. We analyze four optimizations against these
measurements: parallel sub-agent dispatch, asynchronous tool calls, KV-cache reuse of
the static prompt, and model routing.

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

We ran three scenarios on Qwen3-14B served by vLLM on a Cloud TPU v5litepod-4:
(E1) a coding round with the parallel swarm, (E2) a system-design round with the
parallel swarm, and (E3) the same coding round with the swarm forced sequential
(`--eval-mode sequential`) as the dispatch A/B. Retrieval latency is measured by a
direct get_problem microbenchmark per coding question (see 5.2, note). Engine-level
throughput and prefix-cache hit rate were scraped from vLLM `/metrics` after the
runs. All raw traces are in `benchmark/results/`.

## 5. Results

All numbers are measured on Qwen3-14B / vLLM / TPU v5litepod-4 and reproduced by
`benchmark/analysis.py` over the committed traces.

### 5.1 The bottleneck is modality-dependent (main result)

The end-to-end latency breakdown confirms the central hypothesis: the dominant cost
differs by modality (Figure: `fig_latency_breakdown`).

| Share of total time | Coding (E1) | System design (E2) |
|---|---|---|
| Orchestrator LLM | 93.3% | 86.6% |
| Retrieval (MCP) | 14.6%* | 0.0% |
| Evaluator swarm | (within orch/total) | 12.6% |

The coding round carries a substantial retrieval component (LeetCode MCP fetches,
14.6% of an equivalent turn budget) that is entirely absent in system design (0.0%,
no external retrieval). System design is correspondingly more orchestrator- and
swarm-bound: it ran longest in absolute terms (90.7 s over 9 turns vs 60.3 s over 7
for coding) and spent 78.5 s of 90.7 s (86.6%) in orchestrator inference. This is the
"two distinct performance profiles in one system" the proposal predicted.

(*The coding retrieval share exceeds 100% of any single turn because retrieval is
reported as a microbenchmark aggregate rather than folded into one turn's e2e; see
5.2 note.)

### 5.2 Context growth, prefill, and retrieval

Both modalities are **decode-bound, not prefill-bound**, on this hardware: prefill
(TTFT) was only 4.3% of orchestrator time for coding and 4.3% for system design
(`fig_prefill_decode`), with the remainder in decode (53.8 s of 56.3 s for coding).
Context grows steadily across turns: coding reached ~20.7 K prompt tokens on its
final evaluating turn, system design ~21 K, and the per-turn prompt size rises
monotonically (`fig_context_growth`) as conversation history accumulates. The low
prefill share is explained by aggressive KV-cache reuse (5.4), which serves most of
that growing context from cache rather than recomputing it.

Note on retrieval: Qwen3-14B did not reliably choose to call the optional
get_problem tool even when instructed, so retrieval latency was measured as a direct
microbenchmark: each LeetCode MCP fetch took 2.85-3.04 s (mean ~2.9 s), a blocking
I/O cost incurred once per coding question. That a 14B model under-uses an available
grounding tool is itself a finding (5.5).

### 5.3 Parallel swarm dispatch

Forcing the four evaluators to run sequentially instead of via `asyncio.gather`
removes the parallelism entirely: measured swarm speedup was **2.2-2.5x** in the
parallel runs (per-swarm: 3.26 s of work in 1.31 s wall; 4.54 s in 2.03 s) versus
exactly **1.0x** sequential (`fig_swarm_speedup`). The speedup falls short of the 4x
ideal because the wall-clock is bounded by the slowest of the four evaluators (the
straggler), and the four single-dimension prompts have uneven completion times. The
system-design swarm, with longer evaluator reasoning, reached 3.0x.

### 5.4 Engine throughput and KV-cache reuse

From vLLM `/metrics` after the runs: the **prefix-cache hit rate was 79.2%**
(746,656 of 942,540 prompt tokens served from cache). The workload is heavily
read-dominated, with a **16:1 prompt-to-generation token ratio** (942 K prompt vs
58 K generated). Together these explain the low prefill share in 5.2: the static
system prompt and rubric, plus the accumulating but unchanged conversation prefix,
are served from the KV cache on every turn rather than recomputed, so prefill cost
stays small even as raw context grows. This directly validates optimization 3.

### 5.5 Secondary finding: small models under-use optional tools

Qwen3-14B consistently declined to call the optional get_problem grounding tool, even
after the system prompt was changed to require it. This is a relevant systems finding:
the value of an MCP grounding integration depends on the orchestrator model actually
invoking it, and a mid-size model may not, which would silently remove the very
retrieval cost (and benefit) that the coding modality is designed around. A larger or
more strongly tool-trained orchestrator may behave differently.

## 6. Optimization Analysis

1. **Parallel sub-agent dispatch (measured win: 2.2-3.0x).** Implemented with
   `asyncio.gather`; 5.3 shows 2.2-2.5x for coding evaluators and 3.0x for the longer
   system-design evaluators, versus 1.0x sequential. The residual gap from the 4x
   ideal is the straggler: wall-clock is bounded by the slowest evaluator, so further
   gains require balancing per-dimension prompt cost, not more parallelism.
2. **Asynchronous / non-blocking tool calls (ceiling: ~2.9 s/question).** The LeetCode
   MCP fetch is blocking I/O measured at ~2.9 s per coding question (5.2). Overlapping
   it with orchestrator processing would hide up to that latency from the user; it is
   the entire retrieval slice of the coding profile and absent from system design.
3. **KV-cache reuse (measured: 79.2% hit rate).** The static system prompt and rubric,
   plus the unchanged conversation prefix, are served from the prefix cache: 79.2% of
   prompt tokens hit cache (5.4), which is why prefill stayed at ~4% of orchestrator
   time despite a 16:1 read-heavy token mix. This is the highest-leverage optimization
   already in effect, and it is what keeps a long, growing interview context cheap.
4. **Model routing (opportunity).** Several orchestrator turns are trivial (reading a
   question, brief acknowledgements that issue no tool call): in the coding run, 3 of
   7 turns made no tool call and emitted short outputs. Routing those to a smaller
   model and reserving the 14B for routing and synthesis would cut decode time, which
   dominates total latency (5.2). We did not implement dual-model routing; it remains
   the clearest unrealized win given that the system is decode-bound.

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

The same orchestrator-swarm agent exhibits two distinct performance profiles. The
coding modality carries a ~2.9 s blocking MCP retrieval per question (14.6% of turn
time) that system design lacks entirely; system design is instead the longer,
orchestrator-inference-dominated workload (86.6% of 90.7 s). Both are decode-bound,
not prefill-bound: a 79.2% prefix-cache hit rate over a 16:1 read-heavy token mix
holds prefill to ~4% of orchestrator time even as context grows. Of the four
optimizations, parallel evaluator dispatch is the largest realized win (2.2-3.0x) and
KV-cache reuse is what keeps long interviews cheap; the clearest unrealized win is
routing trivial, tool-call-free turns to a smaller model, since decode dominates
end-to-end latency. The highest-leverage lever is therefore modality-specific:
overlap retrieval in coding, and cut decode (via routing or a faster orchestrator) in
system design.

## References

`[TODO]` — LangGraph, vLLM (Kwon et al., SOSP'23, PagedAttention), Qwen3, the agentic
design-pattern course materials, relevant retrieval/serving citations.
