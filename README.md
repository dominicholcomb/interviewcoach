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
- `models.py` — `get_chat_model(role)`, the provider-neutral LangChain model factory.
- `graph.py` — the LangGraph ReAct interview agent (state, agent/tools nodes, checkpointer).
- `tools.py` — the agent's tools (flow, web search, LeetCode MCP wiring, the `evaluate_answer` swarm trigger).
- `evaluators.py` — the parallel evaluator swarm (per-dimension structured scoring).
- `questions.py` — fixed coding + system-design question banks.
- `app.py` — Streamlit front-end (setup screen + interview) that drives the agent.

## Build status

- [x] Step 1 — backend smoke test (Streamlit chat → orchestrator model)
- [x] Step 2a — LangGraph orchestrator plumbing (graph + checkpointer + streaming)
- [x] Step 2b — setup screen (role/company/modality) + structured interview + question banks
- [x] Step 3a — agent-driven flow: ReAct agent + flow/competency tools (no external deps)
- [x] Step 3b — DuckDuckGo web search tool (system design grounding)
- [x] Step 3c — LeetCode MCP grounding (coding) + async event-loop bridge
- [x] Step 4 — parallel evaluator swarm (4 Haiku sub-agents) via `evaluate_answer` tool
- [ ] Step 5 — router refinements + richer feedback synthesis
- [ ] Step 7 — swap to vLLM on TPU + benchmark hooks
- [ ] Step 3 — question banks + tools (LeetCode MCP, web search)
- [ ] Step 4 — evaluator → 4-way parallel swarm
- [ ] Step 5 — router + feedback synthesis
- [ ] Step 6 — competency to-do tracker + full session flow
- [ ] Step 7 — swap to vLLM on TPU + benchmark hooks
