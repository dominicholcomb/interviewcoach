#!/usr/bin/env bash
# setup_vllm.sh — Install NVIDIA drivers + Docker + run vLLM. Run ON the GCP VM.
#
# Usage:
#   bash ~/setup_vllm.sh
#
# On first run it installs drivers and asks you to reboot.
# After reboot, run it again — it skips drivers and starts the server.
#
# Override defaults:
#   MODEL=Qwen/Qwen3-14B PORT=8000 bash ~/setup_vllm.sh

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
API_KEY="${VLLM_API_KEY:-EMPTY}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  vLLM Setup — InterviewCoach"
echo "  Model : $MODEL"
echo "  Port  : $PORT"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── 1. NVIDIA drivers (skip if already installed) ───────────────────────────
if command -v nvidia-smi &>/dev/null; then
  echo ""
  echo "[drivers] Already installed — skipping."
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
  echo ""
  echo "[1/4] Installing NVIDIA drivers (this takes ~3 minutes)..."
  sudo apt-get update -qq
  sudo apt-get install -y -qq ubuntu-drivers-common
  sudo ubuntu-drivers install
  echo ""
  echo "  ✓ Drivers installed. You must reboot before continuing."
  echo ""
  echo "  Run: sudo reboot"
  echo "  Then SSH back in and re-run this script:"
  echo "    gcloud compute ssh interviewcoach-vllm --zone=us-central1-a"
  echo "    bash ~/setup_vllm.sh"
  exit 0
fi

# ── 2. Docker ────────────────────────────────────────────────────────────────
echo ""
echo "[2/4] Ensuring Docker is installed..."
if command -v docker &>/dev/null; then
  echo "  ✓ Already installed."
else
  curl -fsSL https://get.docker.com | sudo bash
  sudo usermod -aG docker "$USER"
  echo "  ✓ Docker installed."
fi

# ── 3. NVIDIA Container Toolkit ─────────────────────────────────────────────
echo ""
echo "[3/4] Ensuring NVIDIA Container Toolkit is installed..."
if dpkg -l | grep -q nvidia-container-toolkit; then
  echo "  ✓ Already installed."
else
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -sL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
  sudo apt-get update -qq
  sudo apt-get install -y -qq nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  echo "  ✓ NVIDIA Container Toolkit installed."
fi

# ── 4. Start vLLM via Docker ─────────────────────────────────────────────────
echo ""
echo "[4/4] Starting vLLM server (pulling image + loading model — ~10 min first time)..."

# Stop any existing container
sudo docker rm -f vllm 2>/dev/null || true

sudo docker run -d \
  --gpus all \
  --name vllm \
  -p "${PORT}:8000" \
  --restart unless-stopped \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  vllm/vllm-openai:latest \
  --model "$MODEL" \
  --api-key "$API_KEY" \
  --max-model-len "$MAX_MODEL_LEN" \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser hermes

echo "  ✓ Container started. Waiting for model to load..."
for i in $(seq 1 72); do
  if sudo docker exec vllm curl -sf "http://localhost:8000/health" &>/dev/null; then
    echo ""
    echo "  ✓ vLLM is ready!"
    break
  fi
  if [ "$i" -eq 72 ]; then
    echo ""
    echo "  ✗ Timed out. Check logs: sudo docker logs -f vllm"
    exit 1
  fi
  sleep 5
  echo -n "."
done

EXTERNAL_IP=$(curl -sf "http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip" \
  -H "Metadata-Flavor: Google" 2>/dev/null || echo "<VM_EXTERNAL_IP>")

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  vLLM is running!"
echo ""
echo "  View logs  : sudo docker logs -f vllm"
echo "  Health     : curl http://localhost:${PORT}/health"
echo "  Models     : curl http://localhost:${PORT}/v1/models"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "  Add these to your LOCAL .env:"
echo "    LLM_PROVIDER=vllm"
echo "    VLLM_BASE_URL=http://${EXTERNAL_IP}:${PORT}/v1"
echo "    ORCHESTRATOR_MODEL=$MODEL"
echo "    EVALUATOR_MODEL=$MODEL"
echo "    VLLM_API_KEY=$API_KEY"
echo ""
