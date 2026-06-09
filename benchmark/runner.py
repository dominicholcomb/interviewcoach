"""Headless interview-trace runner: drives the graph with no Streamlit.

Replays a scripted scenario (a fixed sequence of candidate messages) against the
LangGraph interview agent, attaching a BenchmarkCallback so every LLM and tool call
is timed and token-counted. Emits one JSONL trace per run (CONTRACT.md).

Usage:
    python -m benchmark.runner benchmark/scenarios/coding_two_sum.yaml
    python -m benchmark.runner <scenario.yaml> --eval-mode sequential
    python -m benchmark.runner <scenario.yaml> --out benchmark/results/foo.jsonl

The provider is whatever config.py resolves (the LLM_PROVIDER env var): mock for the
free smoke test, vllm for the real measurements. No code change to switch.

Swarm records are reconstructed from the custom stream events evaluate_swarm already
emits, so we get wall-clock and per-evaluator timings without instrumenting it twice.
"""
import argparse
import asyncio
import os
import time
import urllib.request
import urllib.error
import warnings
from pathlib import Path

import yaml

import config
from benchmark.callbacks import BenchmarkCallback
from benchmark.trace import TraceWriter


def _fetch_vllm_metrics() -> str | None:
    """Fetch the raw Prometheus metrics from the vLLM server.

    Returns the text body, or None if unavailable (mock provider, network error).
    Uses the base URL from config so it works for both GPU and TPU setups.
    """
    if config.PROVIDER == "mock":
        return None
    base = (config.VLLM_BASE_URL or "").rstrip("/v1").rstrip("/")
    if not base:
        return None
    url = f"{base}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return resp.read().decode("utf-8")
    except Exception as e:
        print(f"[runner] /metrics unavailable ({type(e).__name__}): {url}")
        return None

# The checkpointer serializes the evaluators' structured-output objects, which emits
# a noisy-but-harmless Pydantic warning about the `parsed` field. Silence just that
# one message so the progress output stays readable.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

# Each scenario starts with this hidden control turn (mirrors app.py) to make the
# orchestrator pose the first question.
_KICKOFF = "Please begin the interview."


def _role_for(orch_model: str, eval_model: str):
    """Map a model id seen by the callback to its logical role.

    When both roles share one model id (the single-server plan) they can't be told
    apart by id, so the call defaults to orchestrator; the callback's node tag
    disambiguates.
    """
    def role_for(model_name: str) -> str:
        if eval_model and model_name == eval_model and model_name != orch_model:
            return "evaluator"
        return "orchestrator"
    return role_for


# The coding-grounding MCP tools the agent may call (all auth-free), same set as app.py.
_LEETCODE_TOOLS = {"get_problem", "list_problem_solutions", "get_problem_solution",
                   "search_problems"}


async def _bench_retrieval(tools, scenario, writer, cb):
    """Time a direct get_problem fetch for each coding question and emit mcp records.

    Agent-independent: we call the MCP tool ourselves so retrieval latency is always
    measured (the orchestrator doesn't reliably choose to retrieve). Reported as a
    microbenchmark in the writeup, distinct from agent-driven tool calls.
    """
    from questions import BANKS
    get_problem = next((t for t in tools if t.name == "get_problem"), None)
    if get_problem is None:
        return
    slugs = [q["id"] for q in BANKS.get(scenario["modality"], [])]
    print(f"[runner] retrieval microbenchmark: {len(slugs)} get_problem fetches")
    for slug in slugs:
        t0 = time.monotonic()
        ok = True
        try:
            await get_problem.ainvoke({"titleSlug": slug})
        except Exception as e:
            ok = False
            print(f"    get_problem({slug}) failed: {type(e).__name__}")
        elapsed = round(time.monotonic() - t0, 4)
        writer.tool_call(turn_index=-1, tool="get_problem", kind="mcp", elapsed=elapsed)
        print(f"    get_problem({slug}): {elapsed:.2f}s{'' if ok else ' (failed)'}")


async def _load_mcp_tools():
    """Load the LeetCode MCP tools so coding rounds exercise real retrieval.

    Mirrors app.py. Returns [] (degrading gracefully) if Node/MCP is unavailable, in
    which case the coding round runs without retrieval and retrieval_s will be 0.
    """
    if config.PROVIDER == "mock":
        return []
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
        client = MultiServerMCPClient({"leetcode": {
            "transport": "stdio", "command": "npx",
            "args": ["-y", "@jinzcdev/leetcode-mcp-server", "--site", "global"],
        }})
        tools = await asyncio.wait_for(client.get_tools(), timeout=120)
        loaded = [t for t in tools if t.name in _LEETCODE_TOOLS]
        print(f"[runner] LeetCode MCP: loaded {len(loaded)} tools")
        return loaded
    except Exception as e:
        print(f"[runner] LeetCode MCP unavailable ({type(e).__name__}); coding round "
              "runs without retrieval grounding")
        return []


async def run_scenario(scenario_path, out_path=None, eval_mode="parallel"):
    from graph import build_graph

    scenario = yaml.safe_load(Path(scenario_path).read_text())
    modality = scenario["modality"]
    role = scenario.get("role", "Backend Engineer")
    company = scenario.get("company", "Netflix")
    turns_script = scenario["turns"]  # list of candidate message strings
    stem = Path(scenario_path).stem

    ts = time.strftime("%Y%m%dT%H%M%S")
    run_id = f"{modality.replace(' ', '_')}-{config.PROVIDER}-{ts}"
    out_path = Path(out_path) if out_path else \
        Path("benchmark/results") / f"run-{run_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = TraceWriter(out_path, run_id)
    turn_box = {"i": 0}
    cb = BenchmarkCallback(
        writer,
        role_for=_role_for(config.ORCHESTRATOR_MODEL, config.EVALUATOR_MODEL),
        current_turn=lambda: turn_box["i"],
    )

    # The swarm reads this env var to pick parallel vs sequential dispatch.
    os.environ["BENCH_EVAL_MODE"] = eval_mode

    extra_tools = await _load_mcp_tools() if modality == "coding" else []
    graph = build_graph(extra_tools)
    cfg = {"configurable": {"thread_id": run_id}, "callbacks": [cb]}

    writer.run_meta(
        modality=modality, provider=config.PROVIDER, scenario=stem,
        orchestrator_model=config.ORCHESTRATOR_MODEL,
        evaluator_model=config.EVALUATOR_MODEL,
        role=role, company=company, eval_mode=eval_mode,
        started_at=ts, git_sha=_git_sha(), notes=scenario.get("notes", ""),
    )

    # Snapshot vLLM /metrics before the run — captures the baseline engine state
    # (cache hit rate, tokens processed so far, queue depth).
    metrics_before = _fetch_vllm_metrics()
    if metrics_before:
        writer.vllm_metrics("before", metrics_before)
        print("[runner] vLLM /metrics snapshot: before")

    # Retrieval microbenchmark: time a direct get_problem fetch per coding question.
    # The agent doesn't reliably choose to retrieve, so we measure the MCP fetch
    # latency directly (and honestly report it as a microbenchmark, not agent-driven).
    if modality == "coding" and extra_tools:
        await _bench_retrieval(extra_tools, scenario, writer, cb)

    n_total = 1 + len(turns_script)
    print(f"[runner] {run_id}: {n_total} turns, modality={modality}, "
          f"eval_mode={eval_mode}")
    wall0 = time.monotonic()

    # Turn 0 is the kickoff (pose the first question) with the full initial state.
    first_state = {
        "messages": [("user", _KICKOFF)],
        "role": role, "company": company, "modality": modality,
        "question_index": -1, "asked": [], "coverage": {}, "ended": False,
    }
    await _drive_turn(graph, cfg, first_state, writer, cb, turn_box, n_total=n_total)

    # Then one turn per scripted candidate message.
    for msg in turns_script:
        await _drive_turn(graph, cfg, {"messages": [("user", msg)]},
                          writer, cb, turn_box, candidate_chars=len(msg), n_total=n_total)

    # Snapshot vLLM /metrics after the run — delta vs "before" shows what
    # the benchmark consumed: tokens generated, TTFT increase, cache hit rate.
    metrics_after = _fetch_vllm_metrics()
    if metrics_after:
        writer.vllm_metrics("after", metrics_after)
        print("[runner] vLLM /metrics snapshot: after")

    writer.close()
    print(f"[runner] done: {out_path}  ({turn_box['i']} turns, "
          f"{time.monotonic() - wall0:.1f}s total)")
    return str(out_path)


async def _drive_turn(graph, cfg, state_update, writer, cb, turn_box,
                      candidate_chars=len(_KICKOFF), n_total=0):
    """Run one graph invocation, stream events, write a turn rollup."""
    cb.reset_turn()
    swarm_events = []          # 'done' events, one per evaluator
    swarm_total = None
    swarm_dims = []
    tools_called = []
    n_agent_steps = 0

    ti = turn_box["i"]
    print(f"  turn {ti + 1}/{n_total} ...", flush=True)
    t0 = time.monotonic()
    async for mode, payload in graph.astream(
        state_update, config=cfg, stream_mode=["updates", "custom"]
    ):
        if mode == "custom":
            phase = payload.get("phase")
            if phase == "start":
                swarm_dims = payload.get("dimensions", [])
                print(f"    swarm: dispatching {len(swarm_dims)} evaluators", flush=True)
            elif phase == "done":
                swarm_events.append(payload)
            elif phase == "complete":
                swarm_total = payload.get("total")
        elif mode == "updates":
            agent_up = payload.get("agent")
            if agent_up is not None:
                for m in _msgs(agent_up):
                    tcs = getattr(m, "tool_calls", None) or []
                    for tc in tcs:
                        tools_called.append(tc["name"])
                        print(f"    tool: {tc['name']}", flush=True)
                    if getattr(m, "content", None) or tcs:
                        n_agent_steps += 1
    e2e = time.monotonic() - t0

    # Pull final question_index from checkpointed state.
    snap = (await graph.aget_state(cfg)).values
    qi = snap.get("question_index", -1)

    if swarm_events or swarm_total is not None:
        per = [{"dimension": e.get("dimension"),
                "elapsed": round(e.get("elapsed", 0.0), 4),
                "ok": e.get("assessment") is not None}
               for e in swarm_events]
        writer.swarm(
            turn_index=turn_box["i"],
            dimensions=swarm_dims or [p["dimension"] for p in per],
            wall_clock=round(swarm_total, 4) if swarm_total else None,
            sum_elapsed=round(sum(p["elapsed"] for p in per), 4),
            per_evaluator=per,
        )

    writer.turn(
        turn_index=turn_box["i"],
        question_index=qi,
        candidate_chars=candidate_chars,
        e2e=round(e2e, 4),
        n_agent_steps=n_agent_steps or cb.tally.get("n_agent_steps", 0),
        n_tool_calls=len(tools_called),
        tools_called=tools_called,
        prompt_tokens=cb.tally.get("prompt_tokens", 0),
        completion_tokens=cb.tally.get("completion_tokens", 0),
        context_tokens_at_turn_start=cb.tally.get("context_tokens_at_turn_start", 0),
    )
    swarm_note = f", swarm {swarm_total:.1f}s" if swarm_total else ""
    print(f"    turn {ti + 1} done: {e2e:.1f}s, {len(tools_called)} tool calls, "
          f"{cb.tally.get('prompt_tokens', 0)} prompt tok{swarm_note}", flush=True)
    turn_box["i"] += 1


def _msgs(update):
    items = update if isinstance(update, list) else [update]
    out = []
    for it in items:
        if isinstance(it, dict):
            out.extend(it.get("messages", []) or [])
    return out


def _git_sha() -> str:
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description="Headless interview-trace runner")
    ap.add_argument("scenario", help="path to a scenario YAML")
    ap.add_argument("--out", default=None, help="output JSONL path")
    ap.add_argument("--eval-mode", choices=["parallel", "sequential"],
                    default="parallel", help="evaluator dispatch mode (A/B knob)")
    args = ap.parse_args()
    asyncio.run(run_scenario(args.scenario, args.out, args.eval_mode))


if __name__ == "__main__":
    main()
