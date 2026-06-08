"""Synthetic trace generator: realistic-shaped data for validating the analysis.

Fabricates JSONL traces that match CONTRACT.md so the analysis and plots can be
built and verified without a live backend (the mock provider can't exercise tool
calls, tokens, or TTFT). The numbers are illustrative, not measured. Every run is
tagged provider="synthetic" so it can't be mistaken for a real measurement.

The shapes encode the hypothesis so we can confirm the plots reveal it:
  coding round: notable retrieval (MCP) time, context tokens grow per turn
  system-design round: orchestrator-dominated, negligible retrieval

Seeded for reproducibility. Replace with real benchmark.runner output against
vLLM/Bedrock for the actual paper numbers.

Usage:
    python -m benchmark.synth --outdir benchmark/results
"""
import argparse
import json
import random
from pathlib import Path

from benchmark.trace import TraceWriter

DIMS = {
    "coding": ["correctness", "complexity", "edge cases", "communication"],
    "system design": ["scalability", "data modeling", "failure modes", "trade-offs"],
}


def _swarm(writer, turn_index, dims, rng, base):
    """Emit a swarm record: 4 evaluators, parallel wall-clock is slowest + overhead."""
    per = []
    for d in dims:
        el = round(base + rng.uniform(-0.4, 0.8), 3)
        per.append({"dimension": d, "elapsed": el, "ok": True})
    sum_elapsed = round(sum(p["elapsed"] for p in per), 3)
    wall = round(max(p["elapsed"] for p in per) + rng.uniform(0.05, 0.2), 3)
    writer.swarm(turn_index=turn_index, dimensions=dims,
                 wall_clock=wall, sum_elapsed=sum_elapsed, per_evaluator=per)


def gen_run(modality, outdir, rng, eval_mode="parallel"):
    prov = "synthetic"
    run_id = f"{modality.replace(' ', '_')}-{prov}-{eval_mode}"
    path = Path(outdir) / f"run-{run_id}.jsonl"
    w = TraceWriter(path, run_id)
    coding = modality == "coding"
    w.run_meta(modality=modality, provider=prov, scenario=f"synth_{modality}",
               orchestrator_model="Qwen/Qwen3-14B", evaluator_model="Qwen/Qwen3-14B",
               role="Backend Engineer", company="Netflix", eval_mode=eval_mode,
               started_at="synthetic", git_sha="synthetic",
               notes="SYNTHETIC illustrative data, not a measurement")

    ctx = 1400  # starting orchestrator prompt tokens (system prompt + rubric)
    n_turns = 7
    for ti in range(n_turns):
        # Orchestrator call(s): prompt grows each turn (context growth); decode steady.
        ctx += rng.randint(220, 420) + (90 if coding else 60)
        ttft = round(ctx / rng.uniform(5200, 6400), 3)   # prefill scales with context
        comp = rng.randint(40, 140)
        decode_t = round(comp / rng.uniform(38, 52), 3)   # decode scales with output
        elapsed = round(ttft + decode_t, 3)
        w.llm_call(turn_index=ti, role="orchestrator", node="agent",
                   elapsed=elapsed, ttft=ttft, prompt_tokens=ctx,
                   completion_tokens=comp, decode_tps=round(comp / decode_t, 2))

        tool_time = 0.0
        tools = []
        # Coding turns that pose a question hit the LeetCode MCP (blocking I/O).
        if coding and ti in (0, 3):
            mcp_t = round(rng.uniform(1.2, 2.4), 3)
            w.tool_call(turn_index=ti, tool="get_problem", kind="mcp", elapsed=mcp_t)
            tool_time += mcp_t; tools.append("get_problem")
        # System-design occasionally web-searches (cheap, rare).
        if not coding and ti == 4:
            web_t = round(rng.uniform(0.6, 1.1), 3)
            w.tool_call(turn_index=ti, tool="web_search", kind="web", elapsed=web_t)
            tool_time += web_t; tools.append("web_search")

        # Evaluate once per question (turns 2 and 5 in these scripts).
        swarm_wall = 0.0
        if ti in (2, 5):
            base = 2.0 if coding else 2.8  # design eval reasons longer
            before = _read_last_swarm_wall(path)
            _swarm(w, ti, DIMS[modality], rng, base)
            swarm_wall = _read_last_swarm_wall(path) - before if before else 0
            tools.append("evaluate_answer")

        w.turn(turn_index=ti, question_index=0 if ti < 3 else 1,
               candidate_chars=rng.randint(180, 520), e2e=round(
                   elapsed + tool_time + swarm_wall + rng.uniform(0.05, 0.25), 3),
               n_agent_steps=1, n_tool_calls=len(tools), tools_called=tools,
               prompt_tokens=ctx, completion_tokens=comp,
               context_tokens_at_turn_start=ctx)
    w.close()
    print(f"[synth] wrote {path}")
    return str(path)


def _read_last_swarm_wall(path):
    """Recover the last swarm wall_clock written, to fold into e2e."""
    last = 0.0
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("type") == "swarm" and r.get("wall_clock"):
            last = r["wall_clock"]
    return last


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic benchmark traces")
    ap.add_argument("--outdir", default="benchmark/results")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    gen_run("coding", args.outdir, rng)
    gen_run("system design", args.outdir, rng)
    # An A/B pair for the swarm speedup story (sequential vs parallel) is implicit:
    # sum_elapsed in each swarm record IS the sequential proxy, so one run suffices.
    print("[synth] done. These are ILLUSTRATIVE; replace with real runner output.")


if __name__ == "__main__":
    main()
