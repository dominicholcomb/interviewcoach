# Cloud TPU vLLM Setup

This guide serves vLLM on a **Google Cloud TPU** so InterviewCoach can run on the
project's **Google.org GCP TPU Program** credit (TPU-scoped). It is the TPU
counterpart to `SETUP.md` (GPU). The GPU path is kept as a **fallback** — see
"When to fall back to GPU" below.

> Verified against vLLM TPU + Cloud TPU docs as of June 2026. Both move fast;
> re-check `--help` output and the vLLM TPU feature matrix at deploy time.

---

## ⚠️ Read first — the capability risk

The whole application depends on two LLM-server features:

1. **Tool / function calling** — the orchestrator is a ReAct agent that must emit
   tool calls.
2. **Structured / guided-JSON output** — the four evaluators return a Pydantic
   schema via guided decoding.

On vLLM's **TPU backend** (the separate `tpu-inference` / `vllm-tpu` plugin), as of
2026:

| Feature | TPU status | Source |
|---|---|---|
| Prefix caching (`--enable-prefix-caching`) | ✅ Passing | vLLM TPU feature matrix |
| Tool calling | **Not on the matrix** → unvalidated | server-layer feature; should work, untested on TPU |
| Structured / guided decoding | **❓ Untested** | vLLM TPU feature matrix |

**Therefore `validate_vllm.py` is a hard gate.** Run it the moment the server is up,
**before** any benchmark run. If tool-calling or structured output fail on TPU and
can't be fixed by the fallbacks below, **switch to the GPU path** (`SETUP.md`) — both
features are fully supported in core vLLM on GPU.

---

## Model & accelerator

- **Model:** `Qwen/Qwen3-14B` (~28 GB bf16). Fits v5litepod-4 (64 GB) with room for
  KV cache. Note: 14B is not on the vLLM TPU validated-models list (Qwen3-4B and
  Qwen3-32B are), but the Qwen3 architecture is supported. `validate_vllm.py` is the
  gate that confirms it works.
- **Accelerator:** **v5litepod-4** (4 v5e chips, 16 GB HBM each = 64 GB). This is
  what the project's TPU serving quota allows (4 chips/zone).
- **tensor-parallel = chips:** `--tensor-parallel-size 4` on v5litepod-4.
- **For Qwen3-32B** (the larger, TPU-validated option): needs ~128 GB, i.e.
  v5litepod-8, which requires a serving-quota bump to 8 (see pitfalls).

---

## Known pitfalls (read before starting)

**Two different v5e quotas; the TPU API one is what gates creation.**
`gcloud compute regions describe ...` shows `TPU_LITE_PODSLICE_V5` (Compute Engine),
but `tpu-vm create` is actually gated by the **TPU API** quota
`TPUV5sLitepodServingPerProjectPerZoneForTPUAPI`, which is **4** in us-central1-a for
this project. So v5litepod-4 (4 chips) works out of the box; v5litepod-8 returns HTTP
429 "RESOURCE_EXHAUSTED" until you request a bump. To raise it: IAM & Admin → Quotas
→ filter that metric name → Edit. If a zone is at capacity, try `QUEUED=1 SPOT=1` or
another `ZONE=`.

**v5e zones.** us-central1-a, us-south1-a, us-west1-c, us-west4-a, europe-west4-b.
If one is exhausted, try another with `ZONE=`.

**First server start is slow.** The TPU backend compiles the model graph on startup
— 10–20 min is normal before `/health` returns 200. Don't kill it early; watch
`sudo docker logs -f vllm`.

**External IP.** TPU VMs don't always get an external IP by default. If the IP comes
back empty, you may need to add an access config or front the VM with IAP; the
create script prints the IP if present.

**Confirm the credit is actually applied.** The $500 "Google.org GCP TPU Program"
credit shows in this project's billing account (Billing → Credits). After the first
hour of TPU use, check that its **remaining value has ticked down** — if it hasn't,
the credit's scope is narrower than what you ran (it's TPU-scoped; a GPU VM would
not draw on it), and you're spending the UW account's general funds instead.

---

## Prerequisites

```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
# TPU v5e podslice quota in your zone (this project already has it — see above)
```

If `gcloud` isn't installed: `curl -sSL https://sdk.cloud.google.com | bash`, then
restart your shell.

---

## Step 1 — Create the TPU VM (local machine)

```bash
bash infra/create_tpu.sh
# scarce capacity? use the managed queue + spot:
# QUEUED=1 SPOT=1 bash infra/create_tpu.sh
# different zone:
# ZONE=us-west4-a bash infra/create_tpu.sh
```

For a queued request, wait until `ACTIVE`:
```bash
gcloud compute tpus queued-resources describe interviewcoach-tpu-qr \
  --zone=us-central1-a --project=YOUR_PROJECT_ID
```

---

## Step 2 — Start vLLM (on the TPU VM)

```bash
gcloud compute tpus tpu-vm scp infra/setup_vllm_tpu.sh interviewcoach-tpu: \
  --zone=us-central1-a --project=YOUR_PROJECT_ID
gcloud compute tpus tpu-vm ssh interviewcoach-tpu \
  --zone=us-central1-a --project=YOUR_PROJECT_ID

# on the VM:
bash ~/setup_vllm_tpu.sh
# (override: TOOL_PARSER=qwen3_xml bash ~/setup_vllm_tpu.sh)
```

Wait for `Application startup complete.` then verify:
```bash
curl http://localhost:8000/health     # 200 = healthy
curl http://localhost:8000/v1/models  # should list Qwen/Qwen3-14B
curl http://localhost:8000/metrics    # confirm /metrics is exposed on TPU (may not be)
```

---

## Step 3 — Point the app at the TPU (local machine)

Copy `infra/env.tpu.example` → `.env`, fill in the external IP.

---

## Step 4 — GATE: validate capabilities before experiments

```bash
python validate_vllm.py
```

- **Tool-calling fails?** Restart the server with `TOOL_PARSER=qwen3_xml` (Qwen3's
  native parser) instead of `hermes`.
- **Structured output fails?** Edit `models.structured_method()` to return
  `"json_mode"` instead of `"json_schema"`, and the evaluator system prompt already
  instructs JSON — re-run. If still failing, guided decoding is the TPU gap → fall
  back to GPU.

Only once `validate_vllm.py` reports **ALL CHECKS PASSED** should you run the
benchmark experiments (`benchmark/README.md`).

---

## When to fall back to GPU

If, after trying both tool-parser and `json_mode` fallbacks, tool-calling or
structured output is broken/flaky on TPU, use the GPU path instead:
`infra/SETUP.md` (L4 + Qwen3-14B). Core vLLM on GPU fully supports both features.
Note this would not draw on the TPU-scoped credit — confirm GPU billing first.

---

## Stop / restart / teardown

```bash
# stop credit burn (delete the TPU VM):
bash infra/teardown_tpu.sh
# QUEUED=1 bash infra/teardown_tpu.sh   # if you created via queued resources

# restart vLLM on an existing VM:
gcloud compute tpus tpu-vm ssh interviewcoach-tpu --zone=us-central1-a
sudo docker start vllm && sudo docker logs -f vllm
```

---

## Reference

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-14B` (fits 4 chips) |
| Accelerator | v5litepod-4 (4 chips, 64 GB HBM) |
| Runtime version | `v2-alpha-tpuv5-lite` |
| Docker image | `vllm/vllm-tpu:latest` |
| tensor-parallel | 4 (= chips) |
| Zone | us-central1-a (v5e) |
| Tool parser | `hermes` (fallback `qwen3_xml`) |
