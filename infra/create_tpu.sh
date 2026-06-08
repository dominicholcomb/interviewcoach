#!/usr/bin/env bash
# create_tpu.sh — Provision a Cloud TPU VM for serving vLLM, and open the API port.
#
# This is the TPU counterpart to create_vm.sh (which provisions a GPU VM). We use
# TPU because the project's GCP credit is the "Google.org GCP TPU Program" grant,
# which covers TPU usage. The GPU scripts are kept as a fallback (see SETUP_TPU.md).
#
# Usage:
#   ./infra/create_tpu.sh
#   # override anything via env:
#   ZONE=us-west4-a ./infra/create_tpu.sh
#   QUEUED=1 SPOT=1 ./infra/create_tpu.sh        # queued-resource request (+ spot)
#
# Prerequisites:
#   - gcloud CLI authenticated (gcloud auth login) + project set
#   - TPU quota for the chosen accelerator in the chosen zone
#     (IAM & Admin > Quotas; v6e is scarce — queued/spot helps)
#
# Sizing note: v5e has 16 GB HBM/chip. The TPU API serving quota for this project is
# 4 chips/zone, so v5litepod-4 (4 chips, 64 GB) is the default. That fits Qwen3-14B
# (~28 GB bf16) with room for KV cache. Qwen3-32B would need 8 chips (a quota bump).
# See SETUP_TPU.md.

set -euo pipefail

# ─── Config ──────────────────────────────────────────────────────────────────
PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ACCEL="${ACCEL:-v5litepod-4}"           # 4x v5e chips, 64 GB HBM total (within quota)
ZONE="${ZONE:-us-central1-a}"           # a v5e zone (see SETUP_TPU.md for the list)
TPU_NAME="${TPU_NAME:-interviewcoach-tpu}"
# Runtime/software version is keyed to the TPU generation:
#   v5e (v5litepod)  -> v2-alpha-tpuv5-lite
#   v6e (Trillium)   -> v2-alpha-tpuv6e
VERSION="${VERSION:-v2-alpha-tpuv5-lite}"
VLLM_PORT="${VLLM_PORT:-8000}"
FIREWALL_TAG="vllm-server"
FIREWALL_RULE="allow-vllm-${VLLM_PORT}"
QUEUED="${QUEUED:-0}"                    # 1 = use queued-resources (better for scarce capacity)
SPOT="${SPOT:-0}"                        # 1 = request preemptible/spot capacity (cheaper)
# ───────────────────────────────────────────────────────────────────────────────

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  InterviewCoach — Cloud TPU Setup"
echo "  Project : $PROJECT"
echo "  Zone    : $ZONE"
echo "  TPU     : $TPU_NAME ($ACCEL, $VERSION)"
echo "  Mode    : $([ "$QUEUED" = 1 ] && echo queued-resource || echo on-demand)$([ "$SPOT" = 1 ] && echo ' + spot')"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [[ -z "$PROJECT" ]]; then
  echo "ERROR: No GCP project set. Run: gcloud config set project YOUR_PROJECT_ID"
  exit 1
fi

# ── Firewall rule (idempotent) ──────────────────────────────────────────────
echo ""
echo "[1/3] Ensuring firewall rule '$FIREWALL_RULE' exists..."
if gcloud compute firewall-rules describe "$FIREWALL_RULE" --project="$PROJECT" &>/dev/null; then
  echo "  ✓ Already exists — skipping."
else
  gcloud compute firewall-rules create "$FIREWALL_RULE" \
    --project="$PROJECT" \
    --allow="tcp:${VLLM_PORT}" \
    --target-tags="$FIREWALL_TAG" \
    --description="Allow vLLM API traffic on port ${VLLM_PORT}"
  echo "  ✓ Firewall rule created."
fi

# ── TPU VM creation ───────────────────────────────────────────────────────────
echo ""
echo "[2/3] Creating TPU VM '$TPU_NAME'..."
echo "  (if capacity in this zone is exhausted, retry with QUEUED=1 SPOT=1 or another ZONE=)"

if [[ "$QUEUED" = "1" ]]; then
  # Queued resources enter a managed queue and provision when capacity frees up.
  QR_ID="${TPU_NAME}-qr"
  SPOT_FLAG=""
  [[ "$SPOT" = "1" ]] && SPOT_FLAG="--spot"
  gcloud compute tpus queued-resources create "$QR_ID" \
    --project="$PROJECT" \
    --zone="$ZONE" \
    --node-id="$TPU_NAME" \
    --accelerator-type="$ACCEL" \
    --runtime-version="$VERSION" \
    --tags="$FIREWALL_TAG" \
    $SPOT_FLAG
  echo "  Queued. Watch status until ACTIVE:"
  echo "    gcloud compute tpus queued-resources describe $QR_ID --zone=$ZONE --project=$PROJECT"
  echo "  (then re-run the IP step below once ACTIVE)"
else
  SPOT_FLAG=""
  [[ "$SPOT" = "1" ]] && SPOT_FLAG="--spot"
  gcloud compute tpus tpu-vm create "$TPU_NAME" \
    --project="$PROJECT" \
    --zone="$ZONE" \
    --accelerator-type="$ACCEL" \
    --version="$VERSION" \
    --tags="$FIREWALL_TAG" \
    $SPOT_FLAG
  echo "  ✓ TPU VM created."
fi

# ── Print next steps ──────────────────────────────────────────────────────────
EXTERNAL_IP=$(gcloud compute tpus tpu-vm describe "$TPU_NAME" \
  --project="$PROJECT" --zone="$ZONE" \
  --format="value(networkEndpoints[0].accessConfig.externalIp)" 2>/dev/null || echo "")

echo ""
echo "[3/3] Done."
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  TPU VM     : $TPU_NAME"
echo "  External IP: ${EXTERNAL_IP:-<pending — re-run describe once ACTIVE>}"
[[ -n "$EXTERNAL_IP" ]] && echo "  vLLM URL   : http://${EXTERNAL_IP}:${VLLM_PORT}/v1"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Next steps:"
echo ""
echo "  1. SSH into the TPU VM:"
echo "     gcloud compute tpus tpu-vm ssh $TPU_NAME --zone=$ZONE --project=$PROJECT"
echo ""
echo "  2. Copy the serving script to the VM:"
echo "     gcloud compute tpus tpu-vm scp infra/setup_vllm_tpu.sh $TPU_NAME: --zone=$ZONE --project=$PROJECT"
echo ""
echo "  3. On the VM, run:"
echo "     bash ~/setup_vllm_tpu.sh"
echo ""
echo "  4. Update local .env (copy infra/env.tpu.example -> .env, fill in the IP)."
echo ""
echo "  5. GATE before experiments — confirm tool-calling + structured output work:"
echo "     python validate_vllm.py"
echo ""
echo "  To tear down when done (stops credit burn):"
echo "     ./infra/teardown_tpu.sh"
echo ""
