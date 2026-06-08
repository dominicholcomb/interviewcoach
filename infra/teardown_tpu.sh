#!/usr/bin/env bash
# teardown_tpu.sh — Delete the Cloud TPU VM (and optionally the firewall rule) to
# stop credit burn. Counterpart to teardown.sh (GPU).
#
# Usage:
#   ./infra/teardown_tpu.sh
#   QUEUED=1 ./infra/teardown_tpu.sh     # also delete the queued-resource wrapper
#
# Override defaults with the same env vars used at creation time.

set -euo pipefail

PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
TPU_NAME="${TPU_NAME:-interviewcoach-tpu}"
VLLM_PORT="${VLLM_PORT:-8000}"
FIREWALL_RULE="allow-vllm-${VLLM_PORT}"
QUEUED="${QUEUED:-0}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  InterviewCoach — TPU Teardown"
echo "  Project : $PROJECT"
echo "  Zone    : $ZONE"
echo "  TPU     : $TPU_NAME"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "WARNING: permanently deletes the TPU VM '$TPU_NAME'."
echo ""
read -r -p "Type 'yes' to confirm: " CONFIRM
if [[ "$CONFIRM" != "yes" ]]; then
  echo "Aborted."
  exit 0
fi

echo ""
echo "[1/3] Deleting TPU VM '$TPU_NAME'..."
if gcloud compute tpus tpu-vm describe "$TPU_NAME" --project="$PROJECT" --zone="$ZONE" &>/dev/null; then
  gcloud compute tpus tpu-vm delete "$TPU_NAME" \
    --project="$PROJECT" --zone="$ZONE" --quiet
  echo "  ✓ TPU VM deleted."
else
  echo "  TPU VM not found — skipping."
fi

if [[ "$QUEUED" = "1" ]]; then
  echo ""
  echo "[2/3] Deleting queued-resource wrapper '${TPU_NAME}-qr'..."
  if gcloud compute tpus queued-resources describe "${TPU_NAME}-qr" --project="$PROJECT" --zone="$ZONE" &>/dev/null; then
    gcloud compute tpus queued-resources delete "${TPU_NAME}-qr" \
      --project="$PROJECT" --zone="$ZONE" --quiet --force
    echo "  ✓ Queued resource deleted."
  else
    echo "  Queued resource not found — skipping."
  fi
else
  echo ""
  echo "[2/3] (skipping queued-resource delete; set QUEUED=1 if you used it)"
fi

echo ""
echo "[3/3] Firewall rule '$FIREWALL_RULE'..."
echo "  Left in place (harmless, shared with the GPU path). To remove it:"
echo "    gcloud compute firewall-rules delete $FIREWALL_RULE --project=$PROJECT --quiet"

echo ""
echo "  ✓ TPU resources cleaned up. Credit burn stopped."
echo ""
