#!/usr/bin/env bash
# create_vm.sh — Provision a GCP GPU VM and open the vLLM port.
#
# Usage:
#   ./infra/create_vm.sh
#
# Override any default with an env var before running:
#   VM_NAME=my-vm ZONE=us-west1-b ./infra/create_vm.sh
#
# Prerequisites:
#   - gcloud CLI installed and authenticated (gcloud auth login)
#   - A GCP project set (gcloud config set project YOUR_PROJECT_ID)
#   - GPU quota in your chosen zone (request via IAM & Admin > Quotas if needed)

set -euo pipefail

# ─── Config ────────────────────────────────────────────────────────────────────
PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-interviewcoach-vllm}"
MACHINE_TYPE="${MACHINE_TYPE:-n1-standard-8}"
GPU_TYPE="${GPU_TYPE:-nvidia-tesla-t4}"   # T4 = 16 GB VRAM, fits Qwen3-8B
GPU_COUNT="${GPU_COUNT:-1}"
DISK_SIZE="${DISK_SIZE:-100}"             # GB; model weights alone are ~15 GB
VLLM_PORT="${VLLM_PORT:-8000}"
FIREWALL_TAG="vllm-server"
FIREWALL_RULE="allow-vllm-${VLLM_PORT}"
# Plain Ubuntu 22.04 — CUDA drivers + vLLM installed via setup_vllm.sh.
IMAGE_FAMILY="ubuntu-2204-lts"
IMAGE_PROJECT="ubuntu-os-cloud"
# ───────────────────────────────────────────────────────────────────────────────

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  InterviewCoach — GCP VM Setup"
echo "  Project : $PROJECT"
echo "  Zone    : $ZONE"
echo "  VM      : $VM_NAME"
echo "  GPU     : ${GPU_COUNT}x $GPU_TYPE"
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

# ── VM creation ─────────────────────────────────────────────────────────────
echo ""
echo "[2/3] Creating VM '$VM_NAME'..."
echo "  (This takes ~2 minutes — GCP is provisioning a GPU instance)"
gcloud compute instances create "$VM_NAME" \
  --project="$PROJECT" \
  --zone="$ZONE" \
  --machine-type="$MACHINE_TYPE" \
  --accelerator="type=${GPU_TYPE},count=${GPU_COUNT}" \
  --image-family="$IMAGE_FAMILY" \
  --image-project="$IMAGE_PROJECT" \
  --boot-disk-size="${DISK_SIZE}GB" \
  --boot-disk-type="pd-ssd" \
  --maintenance-policy="TERMINATE" \
  --tags="$FIREWALL_TAG"

echo "  ✓ VM created."

# ── Print next steps ────────────────────────────────────────────────────────
EXTERNAL_IP=$(gcloud compute instances describe "$VM_NAME" \
  --project="$PROJECT" \
  --zone="$ZONE" \
  --format="get(networkInterfaces[0].accessConfigs[0].natIP)")

echo ""
echo "[3/3] Done. VM is booting."
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  External IP : $EXTERNAL_IP"
echo "  vLLM URL    : http://${EXTERNAL_IP}:${VLLM_PORT}/v1"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Next steps:"
echo ""
echo "  1. Wait ~2 min for the VM to finish booting, then SSH in:"
echo "     gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT"
echo ""
echo "  2. Copy the vLLM setup script to the VM:"
echo "     gcloud compute scp infra/setup_vllm.sh $VM_NAME:~ --zone=$ZONE --project=$PROJECT"
echo ""
echo "  3. On the VM, run:"
echo "     bash ~/setup_vllm.sh"
echo ""
echo "  4. Update your local .env (copy infra/env.vllm.example → .env and fill in):"
echo "     VLLM_BASE_URL=http://${EXTERNAL_IP}:${VLLM_PORT}/v1"
echo ""
echo "  To tear down everything when done:"
echo "     ./infra/teardown.sh"
echo ""
