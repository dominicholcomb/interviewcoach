#!/usr/bin/env bash
# setup_vllm_tpu.sh — Start vLLM on a Cloud TPU VM. Run ON the TPU VM.
#
# Usage:
#   bash ~/setup_vllm_tpu.sh
#   MODEL=Qwen/Qwen3-32B TP=4 bash ~/setup_vllm_tpu.sh
#
# Uses the official vLLM TPU Docker image (vllm/vllm-tpu). The TPU backend is the
# `tpu-inference` plugin — distinct from the GPU build. See SETUP_TPU.md.
#
# IMPORTANT (capability risk): tool-calling and structured/guided decoding are NOT
# on the validated TPU feature matrix as of 2026. This script enables the flags;
# `validate_vllm.py` (run from your laptop against this server) is the gate that
# proves they actually work before any benchmark run.

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-14B}"      # fits v5litepod-4 (64 GB) within the 4-chip quota
PORT="${PORT:-8000}"
API_KEY="${VLLM_API_KEY:-EMPTY}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
TP="${TP:-4}"                          # tensor-parallel = number of TPU chips (v5litepod-4 -> 4)
TOOL_PARSER="${TOOL_PARSER:-hermes}"   # try 'qwen3_xml' if hermes mis-parses Qwen3
DOCKER_URI="${DOCKER_URI:-vllm/vllm-tpu:latest}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  vLLM on TPU — InterviewCoach"
echo "  Model       : $MODEL"
echo "  Port        : $PORT"
echo "  TP (chips)  : $TP   (v5litepod-4 -> 4)"
echo "  Tool parser : $TOOL_PARSER"
echo "  Image       : $DOCKER_URI"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── 1. Docker (TPU VM images usually ship with it; install if missing) ───────
echo ""
echo "[1/3] Ensuring Docker is available..."
if command -v docker &>/dev/null; then
  echo "  ✓ Docker present."
else
  curl -fsSL https://get.docker.com | sudo bash
  sudo usermod -aG docker "$USER" || true
  echo "  ✓ Docker installed."
fi

# ── 2. Pull the vLLM TPU image ───────────────────────────────────────────────
echo ""
echo "[2/3] Pulling $DOCKER_URI (large; first pull takes several minutes)..."
sudo docker pull "$DOCKER_URI"

# ── 3. Serve ──────────────────────────────────────────────────────────────────
echo ""
echo "[3/3] Starting vLLM (model load + compile on TPU — first start is slow)..."

# Stop any prior container.
sudo docker rm -f vllm 2>/dev/null || true

# TPU containers need privileged access to the TPU devices and host networking.
# --shm-size is large because vLLM uses shared memory heavily.
sudo docker run -d \
  --name vllm \
  --privileged \
  --net=host \
  --shm-size=16gb \
  -v /dev/shm:/dev/shm \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  --restart unless-stopped \
  ${HF_TOKEN:+-e HF_TOKEN=$HF_TOKEN} \
  "$DOCKER_URI" \
  vllm serve "$MODEL" \
  --download-dir /tmp \
  --port "$PORT" \
  --api-key "$API_KEY" \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --enable-auto-tool-choice \
  --tool-call-parser "$TOOL_PARSER" \
  --enable-prefix-caching

echo "  ✓ Container started. Waiting for the server to come up (compile can take 10-20 min)..."
for i in $(seq 1 240); do
  if curl -sf "http://localhost:${PORT}/health" &>/dev/null; then
    echo ""
    echo "  ✓ vLLM is ready!"
    break
  fi
  if [ "$i" -eq 240 ]; then
    echo ""
    echo "  ✗ Timed out after 20 min. Check logs: sudo docker logs -f vllm"
    exit 1
  fi
  sleep 5
  echo -n "."
done

EXTERNAL_IP=$(curl -sf "http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip" \
  -H "Metadata-Flavor: Google" 2>/dev/null || echo "<TPU_EXTERNAL_IP>")

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  vLLM is running on TPU!"
echo ""
echo "  Logs    : sudo docker logs -f vllm"
echo "  Health  : curl http://localhost:${PORT}/health"
echo "  Models  : curl http://localhost:${PORT}/v1/models"
echo "  Metrics : curl http://localhost:${PORT}/metrics   (verify it's exposed on TPU)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "  Add to your LOCAL .env:"
echo "    LLM_PROVIDER=vllm"
echo "    VLLM_BASE_URL=http://${EXTERNAL_IP}:${PORT}/v1"
echo "    ORCHESTRATOR_MODEL=$MODEL"
echo "    EVALUATOR_MODEL=$MODEL"
echo "    VLLM_API_KEY=$API_KEY"
echo ""
echo "  THEN, from your laptop, run the capability gate before any experiment:"
echo "    python validate_vllm.py"
echo "  If tool-calling fails, restart with TOOL_PARSER=qwen3_xml. If structured"
echo "  output fails, switch models.structured_method() to 'json_mode' (see SETUP_TPU.md)."
echo ""
