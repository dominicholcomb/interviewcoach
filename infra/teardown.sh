#!/usr/bin/env bash
# teardown.sh — Delete the GCP VM and firewall rule to stop incurring costs.
#
# Usage:
#   ./infra/teardown.sh
#
# Uses the same defaults as create_vm.sh — override with env vars if you
# changed them at creation time.

set -euo pipefail

PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-interviewcoach-vllm}"
VLLM_PORT="${VLLM_PORT:-8000}"
FIREWALL_RULE="allow-vllm-${VLLM_PORT}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  InterviewCoach — Teardown"
echo "  Project : $PROJECT"
echo "  Zone    : $ZONE"
echo "  VM      : $VM_NAME"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "WARNING: This will permanently delete:"
echo "  - VM instance  : $VM_NAME"
echo "  - Firewall rule: $FIREWALL_RULE"
echo ""
read -r -p "Type 'yes' to confirm: " CONFIRM
if [[ "$CONFIRM" != "yes" ]]; then
  echo "Aborted."
  exit 0
fi

echo ""
echo "[1/2] Deleting VM '$VM_NAME'..."
if gcloud compute instances describe "$VM_NAME" --project="$PROJECT" --zone="$ZONE" &>/dev/null; then
  gcloud compute instances delete "$VM_NAME" \
    --project="$PROJECT" \
    --zone="$ZONE" \
    --quiet
  echo "  ✓ VM deleted."
else
  echo "  VM not found — skipping."
fi

echo ""
echo "[2/2] Deleting firewall rule '$FIREWALL_RULE'..."
if gcloud compute firewall-rules describe "$FIREWALL_RULE" --project="$PROJECT" &>/dev/null; then
  gcloud compute firewall-rules delete "$FIREWALL_RULE" \
    --project="$PROJECT" \
    --quiet
  echo "  ✓ Firewall rule deleted."
else
  echo "  Rule not found — skipping."
fi

echo ""
echo "  ✓ All resources cleaned up. No further charges will accrue."
echo ""
