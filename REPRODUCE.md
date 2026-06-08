# Reproducing the results

End-to-end steps to recreate the measurements in `paper/paper.md` from a clean
checkout. The committed traces in `benchmark/results/` already let you regenerate the
figures without any cloud setup (step 4 alone); steps 1-3 recreate the raw data.

Backend used for the paper: **Qwen3-14B on vLLM, Google Cloud TPU v5litepod-4**.

---

## 0. Local setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --prefer-binary -r requirements.txt   # --prefer-binary avoids a source build of numpy
```

## 1. Bring up the TPU server

Full runbook in `infra/SETUP_TPU.md`. The operational specifics that matter for
recreating these results:

- **Quota.** TPU VM creation is gated by the TPU *API* serving quota
  `TPUV5sLitepodServingPerProjectPerZoneForTPUAPI`, which was **4 chips/zone** for
  this project (the Compute Engine `TPU_LITE_PODSLICE_V5` quota is separate and is
  *not* what gates creation). 4 chips fits Qwen3-14B; Qwen3-32B would need 8 (a quota
  bump).
- **Zone.** `us-central1-a` was capacity-stocked-out (`RESOURCE_EXHAUSTED`).
  **`us-west4-a` had capacity and worked.** Other v5e zones: us-south1-a, us-west1-c,
  europe-west4-b. If a zone is full, try another or `QUEUED=1 SPOT=1`.

```bash
ZONE=us-west4-a bash infra/create_tpu.sh
gcloud compute tpus tpu-vm scp infra/setup_vllm_tpu.sh interviewcoach-tpu: \
  --zone=us-west4-a --project=YOUR_PROJECT
gcloud compute tpus tpu-vm ssh interviewcoach-tpu --zone=us-west4-a --project=YOUR_PROJECT
# on the VM (first start compiles the graph, ~10-20 min before /health is 200):
bash ~/setup_vllm_tpu.sh
```

Point the app at the server: `cp infra/env.tpu.example .env`, then set the URLs to
the VM's external IP. (If your network blocks outbound to port 8000, forward it over
SSH instead and use `localhost:8000` in `.env`.)

## 2. Gate: confirm the backend can do what the agent needs

```bash
python validate_vllm.py        # must print ALL CHECKS PASSED before step 3
```
Tool-calling and structured output are unvalidated on the vLLM TPU backend; this
gate is mandatory. Fallbacks (`TOOL_PARSER=qwen3_xml`, `json_mode`) are in
`infra/SETUP_TPU.md`.

## 3. Run the experiments

```bash
python -m benchmark.runner benchmark/scenarios/coding_two_sum.yaml
python -m benchmark.runner benchmark/scenarios/sysdesign_url_shortener.yaml
python -m benchmark.runner benchmark/scenarios/coding_two_sum.yaml --eval-mode sequential
```
Each writes a `run-*.jsonl` trace to `benchmark/results/`. Notes:
- Coding runs first run a **retrieval microbenchmark**: they time a direct
  `get_problem` MCP fetch per question (~2.9 s each). This is deliberate, Qwen3-14B
  does not reliably choose to call the optional tool itself, so retrieval latency is
  measured directly rather than left to the agent.
- The third run is the sequential evaluator A/B for the swarm-speedup comparison.

Capture engine-level metrics while the server is still up (these die with the VM):
```bash
curl -s http://<HOST>:8000/metrics -H "Authorization: Bearer EMPTY" \
  > benchmark/results/vllm_metrics_snapshot.txt
```
Prefix-cache hit rate = `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total`.

## 4. Build the figures and summary

```bash
python -m benchmark.analysis --indir benchmark/results --outdir benchmark/figures
```
Writes `fig_latency_breakdown.png`, `fig_prefill_decode.png`, `fig_swarm_speedup.png`,
`fig_context_growth.png`, and `summary.json`. This step works on the committed traces
alone, so the figures can be regenerated with no cloud access.

## 5. Tear down (stop billing)

```bash
ZONE=us-west4-a bash infra/teardown_tpu.sh
```

---

## Recreating just the figures (no cloud)

The real traces are committed, so:
```bash
python -m benchmark.analysis --indir benchmark/results --outdir benchmark/figures
```
reproduces every figure and `summary.json` from this checkout alone.

## Validating the pipeline for free (no backend)

```bash
python -m benchmark.synth --outdir benchmark/results        # synthetic, hypothesis-shaped traces
LLM_PROVIDER=mock python -m benchmark.runner benchmark/scenarios/coding_two_sum.yaml
```
Mock exercises the plumbing only (no real tokens, tools, or TTFT). Synthetic traces
are tagged `provider: "synthetic"` and are never mistaken for measurements.
