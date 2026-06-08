# InterviewCoach

A multi-modal technical mock-interview agent (orchestrator + evaluator swarms).
This repo is the **agentic application**, built to run against vLLM but developed
against AWS Bedrock (Claude Sonnet orchestrator + Haiku evaluators) via a
swappable LLM client.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then set AWS_REGION + model ids; ensure AWS creds are configured
```

Enable model access for the Sonnet/Haiku models in the AWS Bedrock console first.

## Run

```bash
streamlit run app.py
```

## Deploy to Streamlit Cloud (to share with partners)

1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io): **New app** → pick this repo, branch, and `app.py`.
3. **Settings → Secrets**: paste the keys from [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) with real values (use a **long-term** Bedrock API key — short-term keys expire in ≤12h).
4. **Settings → Sharing**: make it **private** and add your partners' emails. (A public app would let anyone spend your Bedrock credits.)

Notes:
- `requirements.txt` + `packages.txt` (Node, for the LeetCode MCP) are picked up automatically.
- If Node/MCP can't start on Cloud, the app **degrades gracefully** — coding rounds still work, the sidebar just shows "🔌 LeetCode grounding: off".
- Bedrock model access for Sonnet + Haiku must be enabled in your AWS account/region.

## Where things live

- `config.py` — single provider switch (`bedrock` | `vllm` | `mock`) + per-role models.
- `models.py` — `get_chat_model(role)`, the provider-neutral LangChain model factory;
  `structured_method(role)` picks how structured output is coerced per backend.
- `graph.py` — the LangGraph ReAct interview agent (state, agent/tools nodes, checkpointer).
- `tools.py` — the agent's tools (flow, web search, LeetCode MCP wiring, the `evaluate_answer` swarm trigger).
- `evaluators.py` — the parallel evaluator swarm (per-dimension structured scoring).
- `questions.py` — fixed coding + system-design question banks.
- `app.py` — Streamlit front-end (setup screen + interview) that drives the agent.
- `validate_vllm.py` — M1 gate: proves the served model can do tool-calling + structured output.
- `benchmark/` — the systems-characterization harness (headless runner, callbacks,
  analysis/plots). See [benchmark/README.md](benchmark/README.md) and
  [benchmark/CONTRACT.md](benchmark/CONTRACT.md).
- `infra/` — GCP scripts to serve vLLM. **TPU** (primary, credit-covered):
  [infra/SETUP_TPU.md](infra/SETUP_TPU.md). **GPU** (fallback): [infra/SETUP.md](infra/SETUP.md).
- `paper/paper.md` — the workshop writeup with measured results.
- [REPRODUCE.md](REPRODUCE.md) — end-to-end steps to recreate the paper's results.

## Build status

- [x] Step 1 — backend smoke test (Streamlit chat → orchestrator model)
- [x] Step 2a — LangGraph orchestrator plumbing (graph + checkpointer + streaming)
- [x] Step 2b — setup screen (role/company/modality) + structured interview + question banks
- [x] Step 3a — agent-driven flow: ReAct agent + flow/competency tools
- [x] Step 3b — DuckDuckGo web search tool (system design grounding)
- [x] Step 3c — LeetCode MCP grounding (coding) + async event-loop bridge
- [x] Step 4 — parallel evaluator swarm (4 sub-agents) via `evaluate_answer` tool
- [x] Step 5 — competency coverage tracking + closing feedback synthesis
- [x] Step 6 — GCP vLLM infra scripts (`infra/`) + backend-aware structured output
- [x] Step 7 — benchmark harness (`benchmark/`): headless runner, trace schema, analysis/plots
- [x] Step 8 — Cloud TPU serving path (`infra/*_tpu.sh`, `SETUP_TPU.md`); GPU kept as fallback
- [ ] Step 9 — bring up TPU vLLM (Qwen3-14B on v5litepod-4), pass `validate_vllm.py`, collect real traces
- [ ] Step 10 — workshop paper writeup (`paper/`) with measured results

> **Backend target:** Cloud **TPU** (the GCP credit is TPU-scoped). Serving is
> Qwen3-14B on a v5litepod-4 via vLLM (4-chip serving quota). Tool-calling and
> structured output are unvalidated on the vLLM TPU backend, so `validate_vllm.py`
> is the gate; GPU is the fallback.
