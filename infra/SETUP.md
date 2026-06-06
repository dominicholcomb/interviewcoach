# GCP vLLM Infrastructure Setup

This guide gets a vLLM server running on a GCP GPU VM so the InterviewCoach app
can use it instead of AWS Bedrock. Read the pitfalls section first — it saves time.

---

## Known Pitfalls (read before starting)

**GPU quota is 0 by default.**
New GCP projects cannot create GPU VMs until you request quota. Do this first — it
takes 5–15 minutes for auto-approval. Go to:
IAM & Admin → Quotas → search "GPUs (all regions)" → Edit Quotas → set limit to 1.
Justification: "Course project — running vLLM for LLM inference benchmarking."

**Zone availability.**
GPU SKUs sell out per zone. If `us-central1-a` is exhausted, try `us-central1-b`,
then `us-central1-c`, `us-east1-c`, `us-west1-b`. The script takes a `ZONE=` override.

**T4 vs L4.**
If T4s are unavailable, use the L4 (newer, same price tier, 24 GB VRAM):
```
GPU_TYPE=nvidia-l4 MACHINE_TYPE=g2-standard-8 ZONE=us-central1-b bash create_vm.sh
```

**Cloud Shell loses uploaded files between sessions.**
Don't upload scripts via the Cloud Shell file picker and expect them to persist.
Either re-upload each session, or paste commands directly (the guide below does this).

**vLLM tool-calling requires extra flags.**
Without `--enable-auto-tool-choice --tool-call-parser hermes` the app crashes with
a 400 error when the orchestrator tries to call a tool. The scripts already include
these flags.

---

## Prerequisites

- gcloud CLI authenticated: `gcloud auth login`
- Project set: `gcloud config set project YOUR_PROJECT_ID`
- GPU quota approved (see above)

---

## Step 1 — Create the VM (run in Google Cloud Shell)

Open Cloud Shell in the GCP Console (the `>_` icon, top right).

Upload `infra/create_vm.sh` via the three-dot menu → Upload, or paste the script
directly. Then run:

```bash
bash create_vm.sh
# with L4 GPU if T4 is unavailable:
# GPU_TYPE=nvidia-l4 MACHINE_TYPE=g2-standard-8 bash create_vm.sh
```

Note the **External IP** printed at the end — you'll need it for `.env`.

---

## Step 2 — Install drivers and start vLLM (run on the VM)

SSH into the VM from Cloud Shell:
```bash
gcloud compute ssh interviewcoach-vllm --zone=us-central1-b --project=YOUR_PROJECT_ID
```

### First run — install NVIDIA drivers and reboot

```bash
sudo apt-get update -qq
sudo apt-get install -y ubuntu-drivers-common
sudo ubuntu-drivers install
sudo reboot
```

SSH back in after ~60 seconds.

Verify the GPU is visible:
```bash
nvidia-smi
```

### Second run — install Docker and start vLLM

Paste this entire block:

```bash
# Docker
curl -fsSL https://get.docker.com | sudo bash

# NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -sL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update -qq
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# vLLM (model download is ~15 GB — takes 5-10 min first time)
sudo docker run -d \
  --gpus all \
  --name vllm \
  -p 8000:8000 \
  --restart unless-stopped \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest \
  --model Qwen/Qwen3-8B \
  --api-key EMPTY \
  --max-model-len 8192 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

Watch the logs until `Application startup complete.` appears:
```bash
sudo docker logs -f vllm
```

Verify:
```bash
curl http://localhost:8000/health      # empty 200 = healthy
curl http://localhost:8000/v1/models   # should list Qwen/Qwen3-8B
```

---

## Step 3 — Point the app at vLLM (local machine)

Copy `infra/env.vllm.example` to `.env` at the project root and fill in the IP:

```
LLM_PROVIDER=vllm

VLLM_API_KEY=EMPTY
VLLM_BASE_URL=http://<VM_EXTERNAL_IP>:8000/v1
VLLM_ORCHESTRATOR_URL=http://<VM_EXTERNAL_IP>:8000/v1
VLLM_EVALUATOR_URL=http://<VM_EXTERNAL_IP>:8000/v1

ORCHESTRATOR_MODEL=Qwen/Qwen3-8B
EVALUATOR_MODEL=Qwen/Qwen3-8B
LLM_MAX_TOKENS=1024
```

Then run the app:
```bash
# Windows (PowerShell)
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Stopping and restarting

**Stop billing when not in use:**
```bash
bash infra/teardown.sh
```

**Restart an existing VM** (if you stopped it without deleting):
```bash
gcloud compute instances start interviewcoach-vllm --zone=us-central1-b
gcloud compute ssh interviewcoach-vllm --zone=us-central1-b
sudo docker start vllm
sudo docker logs -f vllm   # wait for startup complete
```

---

## Model sizing reference

| GPU | VRAM | Model | gcloud flags |
|-----|------|-------|--------------|
| T4  | 16 GB | Qwen/Qwen3-8B | default |
| L4  | 24 GB | Qwen/Qwen3-14B | `GPU_TYPE=nvidia-l4 MACHINE_TYPE=g2-standard-8` |
| A100 | 80 GB | Qwen/Qwen3-30B-A3B | `GPU_TYPE=nvidia-tesla-a100 MACHINE_TYPE=a2-highgpu-1g` |
