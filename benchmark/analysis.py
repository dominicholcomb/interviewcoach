"""Analysis: load benchmark JSONL traces, compute derived metrics, render plots.

Reads one or more run files (CONTRACT.md) and produces the figures the writeup needs
to evaluate the modality-bottleneck hypothesis and the four optimizations:

  fig_latency_breakdown.png   per-turn e2e split: orchestrator vs retrieval vs swarm
  fig_prefill_decode.png      prefill (TTFT) vs decode share of orchestrator calls
  fig_swarm_speedup.png       parallel vs sequential evaluator dispatch (speedup)
  fig_context_growth.png      orchestrator prompt tokens vs turn index (prefill cost)

Usage:
    python -m benchmark.analysis benchmark/results/run-*.jsonl
    python -m benchmark.analysis --indir benchmark/results --outdir benchmark/figures

Runs on real, partial, or synthetic traces alike. When a field is unavailable
(tokens=0, ttft absent on a non-streaming backend) the metric reports it as missing
rather than fabricating a number.
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


def load_run(path) -> dict:
    """Parse one JSONL trace into {meta, turns, llm_calls, tool_calls, swarms, vllm_metrics}."""
    meta, turns, llm, tools, swarms, vllm_metrics = {}, [], [], [], [], []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        t = r.get("type")
        if t == "run_meta":
            meta = r
        elif t == "turn":
            turns.append(r)
        elif t == "llm_call":
            llm.append(r)
        elif t == "tool_call":
            tools.append(r)
        elif t == "swarm":
            swarms.append(r)
        elif t == "vllm_metrics":
            vllm_metrics.append(r)
    turns.sort(key=lambda x: x.get("turn_index", 0))
    return {"path": str(path), "meta": meta, "turns": turns,
            "llm_calls": llm, "tool_calls": tools, "swarms": swarms,
            "vllm_metrics": vllm_metrics}


def summarize(run: dict) -> dict:
    """Compute the headline derived metrics for one run (CONTRACT.md section 1.6)."""
    turns, llm, tools, swarms = (run["turns"], run["llm_calls"],
                                 run["tool_calls"], run["swarms"])

    orch = [c for c in llm if c.get("role") == "orchestrator"]
    retrieval = [t for t in tools if t.get("kind") in ("mcp", "web")]

    e2e_total = sum(t.get("e2e", 0) for t in turns)
    orch_time = sum(c.get("elapsed", 0) for c in orch)
    retrieval_time = sum(t.get("elapsed", 0) for t in retrieval)
    swarm_time = sum(s.get("wall_clock") or 0 for s in swarms)

    # Prefill/decode only where ttft is present.
    ttft_calls = [c for c in orch if c.get("ttft") is not None]
    prefill = sum(c["ttft"] for c in ttft_calls)
    decode = sum(c["elapsed"] - c["ttft"] for c in ttft_calls)

    speedups = [s["sum_elapsed"] / s["wall_clock"]
                for s in swarms if s.get("wall_clock")]

    return {
        "run_id": run["meta"].get("run_id"),
        "modality": run["meta"].get("modality"),
        "provider": run["meta"].get("provider"),
        "eval_mode": run["meta"].get("eval_mode"),
        "n_turns": len(turns),
        "e2e_total_s": round(e2e_total, 3),
        "orchestrator_s": round(orch_time, 3),
        "retrieval_s": round(retrieval_time, 3),
        "swarm_s": round(swarm_time, 3),
        "orchestrator_share": round(orch_time / e2e_total, 3) if e2e_total else None,
        "retrieval_share": round(retrieval_time / e2e_total, 3) if e2e_total else None,
        "prefill_s": round(prefill, 3) if ttft_calls else None,
        "decode_s": round(decode, 3) if ttft_calls else None,
        "prefill_share": round(prefill / (prefill + decode), 3)
                         if ttft_calls and (prefill + decode) else None,
        "mean_swarm_speedup": round(sum(speedups) / len(speedups), 2) if speedups else None,
        "total_prompt_tokens": sum(t.get("prompt_tokens", 0) for t in turns),
        "total_completion_tokens": sum(t.get("completion_tokens", 0) for t in turns),
        "tokens_available": any(t.get("prompt_tokens") for t in turns),
        "vllm": _summarize_vllm_metrics(run.get("vllm_metrics", [])),
    }


def _summarize_vllm_metrics(records: list) -> dict:
    """Compute before→after deltas for key vLLM metrics.

    The delta shows what the benchmark run consumed on the server:
    tokens generated, TTFT increase, etc. Returns {} if no records present.
    """
    before = next((r["parsed"] for r in records if r.get("when") == "before"), {})
    after  = next((r["parsed"] for r in records if r.get("when") == "after"),  {})
    if not before and not after:
        return {}

    def delta(key):
        a, b = after.get(key), before.get(key)
        if a is None or b is None:
            return after.get(key)  # absolute if no before
        return round(a - b, 4)

    def safe_div(a, b):
        return round(a / b, 4) if b else None

    gen_tok = delta("vllm:generation_tokens_total")
    ttft_sum = delta("vllm:time_to_first_token_seconds_sum")
    ttft_cnt = delta("vllm:time_to_first_token_seconds_count")
    e2e_sum  = delta("vllm:e2e_request_latency_seconds_sum")
    e2e_cnt  = delta("vllm:e2e_request_latency_seconds_count")

    return {
        "generation_tokens": gen_tok,
        "prompt_tokens": delta("vllm:prompt_tokens_total"),
        "mean_ttft_s": safe_div(ttft_sum, ttft_cnt),
        "mean_e2e_s": safe_div(e2e_sum, e2e_cnt),
        "prefix_cache_hit_rate": after.get("vllm:prefix_cache_hit_rate"),
        "gpu_cache_usage_perc": after.get("vllm:gpu_cache_usage_perc"),
    }


def fig_latency_breakdown(runs, outdir):
    """Stacked per-run e2e split: orchestrator vs retrieval vs swarm vs other."""
    labels, orch, retr, swarm, other = [], [], [], [], []
    for r in runs:
        s = summarize(r)
        labels.append(f"{s['modality']}\n({s['provider']})")
        o, rt, sw = s["orchestrator_s"], s["retrieval_s"], s["swarm_s"]
        tot = s["e2e_total_s"]
        orch.append(o); retr.append(rt); swarm.append(sw)
        other.append(max(tot - o - rt - sw, 0))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    import numpy as np
    x = np.arange(len(labels))
    b = np.zeros(len(labels))
    for vals, name in [(orch, "orchestrator LLM"), (retr, "retrieval (MCP/web)"),
                       (swarm, "evaluator swarm"), (other, "other/overhead")]:
        ax.bar(x, vals, bottom=b, label=name)
        b = b + np.array(vals)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("cumulative time (s)")
    ax.set_title("End-to-end latency breakdown by modality")
    ax.legend(fontsize=8)
    _save(fig, outdir, "fig_latency_breakdown.png")


def fig_prefill_decode(runs, outdir):
    """Prefill (TTFT) vs decode share for orchestrator calls, per run."""
    import numpy as np
    labels, pf, dc, avail = [], [], [], []
    for r in runs:
        s = summarize(r)
        labels.append(f"{s['modality']}\n({s['provider']})")
        if s["prefill_s"] is None:
            pf.append(0); dc.append(0); avail.append(False)
        else:
            pf.append(s["prefill_s"]); dc.append(s["decode_s"]); avail.append(True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    ax.bar(x, pf, label="prefill (TTFT)")
    ax.bar(x, dc, bottom=pf, label="decode")
    for i, ok in enumerate(avail):
        if not ok:
            ax.text(i, 0.02, "n/a\n(no TTFT)", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("orchestrator time (s)")
    ax.set_title("Prefill vs decode (orchestrator); needs a streaming backend")
    ax.legend(fontsize=8)
    _save(fig, outdir, "fig_prefill_decode.png")


def fig_swarm_speedup(runs, outdir):
    """Parallel vs sequential evaluator wall-clock; bars annotated with speedup."""
    import numpy as np
    # Group swarms by run; show wall_clock and the sequential proxy (sum_elapsed).
    labels, wall, seq = [], [], []
    for r in runs:
        for s in r["swarms"]:
            if not s.get("wall_clock"):
                continue
            labels.append(f"{r['meta'].get('modality','?')[:4]}\nt{s['turn_index']}")
            wall.append(s["wall_clock"]); seq.append(s["sum_elapsed"])
    if not labels:
        _save(_empty("No swarm records (need a tool-calling backend)"),
              outdir, "fig_swarm_speedup.png")
        return
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.9), 4.5))
    x = np.arange(len(labels)); w = 0.38
    ax.bar(x - w/2, seq, w, label="sequential (Σ per-evaluator)")
    ax.bar(x + w/2, wall, w, label="parallel (wall-clock)")
    for i in range(len(labels)):
        if wall[i]:
            ax.text(i, max(seq[i], wall[i]), f"{seq[i]/wall[i]:.1f}x",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("time (s)")
    ax.set_title("Evaluator swarm: parallel dispatch speedup")
    ax.legend(fontsize=8)
    _save(fig, outdir, "fig_swarm_speedup.png")


def fig_context_growth(runs, outdir):
    """Orchestrator prompt tokens (and e2e) vs turn index; the context-growth cost."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax2 = ax.twinx()
    plotted = False
    for r in runs:
        turns = r["turns"]
        xs = [t["turn_index"] for t in turns]
        toks = [t.get("context_tokens_at_turn_start", 0) for t in turns]
        e2e = [t.get("e2e", 0) for t in turns]
        lab = f"{r['meta'].get('modality','?')} ({r['meta'].get('provider','?')})"
        if any(toks):
            ax.plot(xs, toks, marker="o", label=f"{lab} ctx tokens")
            plotted = True
        ax2.plot(xs, e2e, marker="x", linestyle="--", alpha=0.6,
                 label=f"{lab} e2e (s)")
    ax.set_xlabel("turn index")
    ax.set_ylabel("orchestrator prompt tokens at turn start")
    ax2.set_ylabel("turn e2e latency (s)")
    ax.set_title("Context growth across the session"
                 + ("" if plotted else "\n(token counts unavailable on this backend)"))
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7, loc="upper left")
    _save(fig, outdir, "fig_context_growth.png")


def _empty(msg):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.text(0.5, 0.5, msg, ha="center", va="center", wrap=True)
    ax.axis("off")
    return fig


def _save(fig, outdir, name):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    p = Path(outdir) / name
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig)
    print(f"[analysis] wrote {p}")


def main():
    ap = argparse.ArgumentParser(description="Analyze benchmark traces")
    ap.add_argument("globs", nargs="*", help="trace file globs")
    ap.add_argument("--indir", default=None, help="dir of run-*.jsonl")
    ap.add_argument("--outdir", default="benchmark/figures")
    args = ap.parse_args()

    paths = []
    for g in args.globs:
        paths.extend(glob.glob(g))
    if args.indir:
        paths.extend(glob.glob(str(Path(args.indir) / "run-*.jsonl")))
    paths = sorted(set(paths))
    if not paths:
        print("No trace files found.")
        return

    runs = [load_run(p) for p in paths]
    print(f"[analysis] loaded {len(runs)} run(s)\n")
    print(f"{'modality':<16}{'provider':<9}{'eval_mode':<11}{'turns':<6}{'e2e(s)':<9}"
          f"{'orch%':<7}{'retr%':<7}{'prefill%':<10}{'swarmX':<8}"
          f"{'cache_hit':<10}{'mean_ttft':<10}")
    for r in runs:
        s = summarize(r)
        v = s.get("vllm") or {}
        def f(v, suf=""):
            return ("-" if v is None else f"{v}{suf}")
        print(f"{str(s['modality']):<16}{str(s['provider']):<9}"
              f"{str(s.get('eval_mode') or '-'):<11}{s['n_turns']:<6}"
              f"{s['e2e_total_s']:<9}{f(s['orchestrator_share']):<7}"
              f"{f(s['retrieval_share']):<7}{f(s['prefill_share']):<10}"
              f"{f(s['mean_swarm_speedup']):<8}"
              f"{f(v.get('prefix_cache_hit_rate')):<10}"
              f"{f(v.get('mean_ttft_s')):<10}")
    print()

    fig_latency_breakdown(runs, args.outdir)
    fig_prefill_decode(runs, args.outdir)
    fig_swarm_speedup(runs, args.outdir)
    fig_context_growth(runs, args.outdir)

    # Also dump a machine-readable summary for the paper.
    summ = [summarize(r) for r in runs]
    Path(args.outdir, "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"[analysis] wrote {Path(args.outdir, 'summary.json')}")


if __name__ == "__main__":
    main()
