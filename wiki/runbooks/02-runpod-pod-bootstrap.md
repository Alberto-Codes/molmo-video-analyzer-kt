---
title: "RunPod pod bootstrap (H100 + dependencies)"
type: runbook
tags: [runbook, runpod, h100, bootstrap, pod-setup]
created: 2026-04-10
updated: 2026-04-10
---

# RunPod pod bootstrap

**Purpose**: spin up a fresh RunPod H100 pod, install all dependencies, verify GPU access, and prepare the HF cache. Per-pod setup.

**Runs on**: RunPod dashboard + the pod's web terminal or SSH. Once per pod (re-run if the pod is destroyed).

**Time**: ~15-25 minutes (pod provision + package installs + HF cache warm if needed).

**Cost**: ~$0.50-1 for the setup time on H100 80GB ($2.50-3/hr).

## Hardware requirements

| Field | Value |
|---|---|
| GPU | **H100 80GB SXM5** (preferred) or H100 80GB PCIe |
| Container disk | **100 GB** (not the 50 GB default) |
| Volume disk | 300 GB persistent (for HF cache + model weights) |
| Volume mount | `/workspace` |
| CPU | ≥ 16 vCPU |
| RAM | ≥ 64 GB |
| Network | default RunPod (no extra config) |

## Template / image

Use the **RunPod PyTorch template** (`runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` or newer). **Not** the vllm/vllm-openai base image — we need flexibility for both vLLM and HF transformers paths.

**Port exposure**: none needed externally. All traffic stays inside the pod (vLLM serves on localhost, LiteLLM calls localhost and Vertex AI).

**Environment variables to set in the RunPod template config** (via the UI):

```
HF_TOKEN=hf_YOUR_TOKEN_HERE
HF_HOME=/workspace/hf
HF_HUB_ENABLE_HF_TRANSFER=1
HF_XET_HIGH_PERFORMANCE=1
```

(These go on PID 1 via the RunPod template. See the sibling `../vllm-kt` project's runpod template memory for why we set them this way.)

## Step 1: Verify the pod came up healthy

Open the pod's web terminal or SSH in:

```bash
ssh root@<pod-ip> -p <pod-ssh-port> -i ~/.ssh/<your-key>
```

Then:

```bash
# GPU check
nvidia-smi

# Expected: 1× H100, 80 GB, 0% util, driver version ≥ 550
```

```bash
# Disk check
df -h /workspace /

# Expected: /workspace ≥ 280 GB free, / ≥ 80 GB free
```

```bash
# PyTorch + CUDA check
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'device', torch.cuda.get_device_name(0))"

# Expected: torch 2.4+, cuda=True, device='NVIDIA H100 80GB HBM3'
```

## Step 2: Bridge the template env vars into the SSH session

Per the RunPod template quirk (env vars set on PID 1 don't propagate to SSH), bridge them manually:

```bash
# Create a sourceable env file from PID 1's environ
cat /proc/1/environ | tr '\0' '\n' | grep -E '^(HF_|HUGGINGFACE_)' > ~/.runpod_env

# Source it
source ~/.runpod_env

# Verify
echo "HF_TOKEN: ${HF_TOKEN:0:8}..."
echo "HF_HOME: $HF_HOME"
echo "HF_HUB_ENABLE_HF_TRANSFER: $HF_HUB_ENABLE_HF_TRANSFER"
```

**Add to `.bashrc` for future sessions**:

```bash
echo 'source ~/.runpod_env' >> ~/.bashrc
```

## Step 3: Create a uv venv and install Python dependencies

We use `uv` for environment management — the same env definition works on laptop (Bazzite + RTX 4090) and on this RunPod pod, so you can develop locally and reproduce exactly on the pod.

```bash
# Install uv if it's not already there (it comes preinstalled on some RunPod images)
which uv || pip install uv

# Create the venv inside /workspace so it persists on the 300 GB volume
cd /workspace
uv venv .venv-mvakt --python 3.12
source /workspace/.venv-mvakt/bin/activate

# Verify we're using the venv's python
which python
python --version
```

**Why Python 3.12**: vLLM, transformers, pydantic, and google-genai all have full 3.12 wheel coverage. 3.13 and 3.14 are newer and may have partial wheel gaps.

**Why `/workspace/.venv-mvakt`**: the venv lives on the 300 GB volume so it survives pod restarts if you re-attach the volume to a new pod. `mvakt` = `molmo-video-analyzer-kt`, disambiguated from any other venvs on the pod.

Install the study's dependency set:

```bash
# Core
uv pip install --upgrade pip

# vLLM (for Molmo 2 + Gemma 4 serving). Use --pre for the nightly if needed
uv pip install vllm>=0.8.0

# HF transformers (for Gemma 4 — needs ≥5.5 or won't recognize `gemma4` architecture)
uv pip install "transformers>=5.5.0" accelerate torchvision torchcodec

# LiteLLM + Vertex AI + google-genai (unified API client + Gemini native)
uv pip install "litellm>=1.60.0" google-cloud-aiplatform google-genai

# Data handling
uv pip install pandas pyarrow datasets

# Pydantic (schema definitions)
uv pip install "pydantic>=2.9.0"

# HF downloads (hf_transfer is the parallel downloader — HF_HUB_ENABLE_HF_TRANSFER=1 requires it)
uv pip install "huggingface_hub[hf_transfer]" hf_transfer

# Judge scoring aggregation
uv pip install scipy scikit-learn

# OpenAI-compat SDK (LiteLLM uses it internally for some providers)
uv pip install openai
```

**Verify**:

```bash
uv pip list 2>/dev/null | grep -iE "^(vllm|transformers|litellm|pandas|pydantic|torchcodec|google-genai)"
```

**Expected output** (versions as of 2026-04-10):
```
google-genai                 1.x.x
litellm                      1.60.x or later
pandas                       2.x.x
pydantic                     2.9.x or later
torchcodec                   0.x.x
transformers                 5.5.x or later
vllm                         0.8.x or later
```

**Add `source /workspace/.venv-mvakt/bin/activate` to `~/.bashrc`** so future shells auto-activate:

```bash
echo 'source /workspace/.venv-mvakt/bin/activate' >> ~/.bashrc
```

## Step 4: Verify HF access

```bash
huggingface-cli whoami
```

**Expected**: your HF username. If it errors, `HF_TOKEN` isn't set or invalid — go back to Step 2.

```bash
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
print('Molmo 2-8B:', api.model_info('allenai/Molmo2-8B').id)
print('Gemma 4 26B A4B:', api.model_info('google/gemma-4-26B-A4B-it').id)
print('Gemma 4 31B:', api.model_info('google/gemma-4-31B-it').id)
"
```

**Expected**: all three print. If any errors with `401` or `403`, accept the model's license in the browser and retry.

## Step 5: Pre-warm HF cache with the model weights

**This is the long step.** Downloads all three open model weights to `/workspace/hf` so they don't need to re-download on every `vllm serve` restart.

```bash
# Molmo 2-8B (~16 GB)
huggingface-cli download allenai/Molmo2-8B --local-dir-use-symlinks False 2>&1 | tail -10

# Gemma 4 26B A4B (~50 GB)
huggingface-cli download google/gemma-4-26B-A4B-it --local-dir-use-symlinks False 2>&1 | tail -10

# Gemma 4 31B dense (~61 GB)
huggingface-cli download google/gemma-4-31B-it --local-dir-use-symlinks False 2>&1 | tail -10
```

**Total download**: ~127 GB. With `hf_transfer` enabled this takes 15-25 minutes on RunPod's network.

**Disk check** after download:

```bash
du -sh /workspace/hf/hub
df -h /workspace
```

**Expected**: `/workspace/hf/hub` is ~127 GB, `/workspace` still has >150 GB free.

## Step 6: Set up Vertex AI credentials on the pod

You have two options for getting GCP ADC onto the pod:

### Option A: Re-auth on the pod (easiest)

```bash
gcloud auth application-default login --no-launch-browser
```

This prints a URL. Open it on your laptop, sign in, and paste the code back. Creates `~/.config/gcloud/application_default_credentials.json` on the pod.

### Option B: Copy ADC from laptop (faster if you re-auth often)

On your laptop:
```bash
scp -P <pod-ssh-port> -i ~/.ssh/<your-key> \
  ~/.config/gcloud/application_default_credentials.json \
  root@<pod-ip>:/root/.config/gcloud/
```

Then on the pod:
```bash
chmod 600 /root/.config/gcloud/application_default_credentials.json
export GOOGLE_APPLICATION_CREDENTIALS=/root/.config/gcloud/application_default_credentials.json
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID
export GOOGLE_CLOUD_LOCATION=us-central1
export GOOGLE_GENAI_USE_VERTEXAI=true
export VERTEXAI_PROJECT=$GOOGLE_CLOUD_PROJECT
export VERTEXAI_LOCATION=$GOOGLE_CLOUD_LOCATION
```

Append the exports to `~/.runpod_env` so they persist:

```bash
cat >> ~/.runpod_env <<'EOF'
export GOOGLE_APPLICATION_CREDENTIALS=/root/.config/gcloud/application_default_credentials.json
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID
export GOOGLE_CLOUD_LOCATION=us-central1
export GOOGLE_GENAI_USE_VERTEXAI=true
export VERTEXAI_PROJECT=YOUR_PROJECT_ID
export VERTEXAI_LOCATION=us-central1
EOF
source ~/.runpod_env
```

## Step 7: Smoke test Vertex AI from the pod

```bash
python3 -c "
from google import genai
client = genai.Client()
resp = client.models.generate_content(
    model='gemini-2.5-flash',
    contents='Say hi in 3 words.',
)
print('Gemini response:', resp.text)
"
```

**Expected**: three-word response. If `DefaultCredentialsError`, re-check Step 6.

## Step 8: Clone the kt (for schema code file)

```bash
cd /workspace
git clone https://github.com/Alberto-Codes/molmo-video-analyzer-kt.git
cd molmo-video-analyzer-kt
ls scripts/  # schema code lives here, per 06-harness-execution.md
```

**If the kt isn't on GitHub yet**: copy `scripts/` directory via scp or rsync from laptop.

## Step 9: Persist the pod state (optional but recommended)

If this pod will survive between sessions, run:

```bash
# Save pip state
pip freeze > /workspace/pip-freeze.txt

# Verify the env file is sourced on login
cat ~/.bashrc | grep runpod_env
```

**If there's a `screen` or `tmux` session running vLLM servers**, persist it across SSH drops:

```bash
# Install if missing
apt-get install -y tmux

# Start a named session
tmux new -s vllm-servers -d

# You can attach later with: tmux attach -t vllm-servers
```

## Checklist before moving to the next runbook

- [ ] `nvidia-smi` shows 1× H100 80GB
- [ ] `df -h /workspace` shows ≥ 150 GB free
- [ ] `echo $HF_TOKEN` shows a token starting with `hf_`
- [ ] `huggingface-cli whoami` succeeds
- [ ] `/workspace/hf/hub` contains ~127 GB of model weights
- [ ] Gemini smoke test returned a response
- [ ] `~/.runpod_env` contains both HF_* and GOOGLE_* env vars
- [ ] `~/.runpod_env` is sourced from `~/.bashrc`

**All boxes ticked?** → `03-dataset-sampling.md`

## Troubleshooting

- **vLLM install fails on dependency conflict**: try `pip install vllm --no-deps` then install missing deps manually. vLLM's pinning can be aggressive.
- **HF download hangs on large files**: `export HF_HUB_DOWNLOAD_TIMEOUT=300` and retry.
- **Gemma 4 fails license check**: the license needs to be accepted from the Gemma 4 model page in a browser signed in with the same HF account as the token.
- **`/workspace` fills up during download**: container disk might be too small. Bump to 150 GB via RunPod UI and restart pod.
- **Gemini smoke test returns a 404 on the model**: wrong region. Try `export GOOGLE_CLOUD_LOCATION=global` or `us-central1`.

## Discoveries log

_Append entries here as issues are found. Format: `YYYY-MM-DD HH:MM | discovery | mitigation`._

- (empty — first execution pending)
