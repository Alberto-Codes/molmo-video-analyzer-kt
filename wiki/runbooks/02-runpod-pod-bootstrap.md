---
title: "RunPod pod bootstrap (H100 + dependencies)"
type: runbook
tags: [runbook, runpod, h100, bootstrap, pod-setup]
created: 2026-04-10
updated: 2026-04-10
execution_log: [2026-04-10]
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
# Create a sourceable env file from PID 1's environ.
# IMPORTANT: prefix every line with `export` — otherwise `source` sets shell
# vars only and the values won't reach child processes like `hf download`.
# (Learned 2026-04-10: without this, HF_HOME was ignored and 67 GB landed on
# /root/.cache/huggingface before we caught it.)
cat /proc/1/environ | tr '\0' '\n' | grep -E '^(HF_|HUGGINGFACE_)' \
  | sed 's/^\([A-Z_]*\)=/export \1=/' > ~/.runpod_env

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

The old `huggingface-cli` command is deprecated in `huggingface_hub` ≥ 1.0 — use `hf` instead. It also doesn't auto-pick up `HF_TOKEN`, so log in explicitly first:

```bash
hf auth login --token "$HF_TOKEN" --add-to-git-credential
hf auth whoami
```

**Expected**: `✓ Logged in` then your HF username. If it errors, `HF_TOKEN` isn't set or invalid — go back to Step 2.

```bash
python3 -c "
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ.get('HF_TOKEN'))
for mid in ['allenai/Molmo2-8B', 'google/gemma-4-26B-A4B-it', 'google/gemma-4-31B-it']:
    print(f'OK   {api.model_info(mid).id}')
"
```

**Expected**: all three print. If any errors with `401` or `403`, accept the model's license in the browser and retry.

## Step 5: Pre-warm HF cache with the model weights

**This is the long step.** Downloads all three open model weights to `/workspace/hf` so they don't need to re-download on every `vllm serve` restart.

Run inside a detached tmux session so the downloads survive SSH drops. Installing tmux first if needed (the RunPod pytorch base image doesn't include it, and the package index is stale — run `apt-get update` first):

```bash
which tmux || (apt-get update && apt-get install -y tmux)

tmux new -s hf-dl -d "bash -lc 'source ~/.runpod_env; source /workspace/.venv-mvakt/bin/activate; (echo === Molmo2-8B ===; hf download allenai/Molmo2-8B 2>&1; echo === gemma-4-26B-A4B-it ===; hf download google/gemma-4-26B-A4B-it 2>&1; echo === gemma-4-31B-it ===; hf download google/gemma-4-31B-it 2>&1; echo === DONE ===) | tee /workspace/hf-download.log'"
```

Poll progress from any SSH session:

```bash
tail -f /workspace/hf-download.log
# or (ctrl-C safe):
du -sh /workspace/hf; df -h /workspace /
```

**Sanity check that HF_HOME was honored**: `/workspace/hf/hub/` should grow. If instead `/root/.cache/huggingface/` is filling up, the `export` fix in Step 2 wasn't applied — kill the tmux session (`tmux kill-session -t hf-dl`), wipe `/root/.cache/huggingface`, redo Step 2, restart Step 5.

**Total download**: ~127 GB. With `hf_transfer` enabled this takes 15-25 minutes on RunPod's network.

**Disk check** after download:

```bash
du -sh /workspace/hf/hub
df -h /workspace
```

**Expected**: `/workspace/hf/hub` is ~127 GB, `/workspace` still has >150 GB free.

## Step 6: Set up Vertex AI credentials on the pod

### Step 6a: Install the gcloud SDK

The RunPod pytorch base image doesn't include `gcloud`. Install it from Google's install script (one-liner, no interactive prompts):

```bash
curl -sSL https://sdk.cloud.google.com | bash -s -- --disable-prompts --install-dir=$HOME
source ~/google-cloud-sdk/path.bash.inc
echo 'source ~/google-cloud-sdk/path.bash.inc' >> ~/.bashrc
gcloud --version | head -2
```

### Step 6b: Authenticate

You have two options:

**Option A: Re-auth on the pod (easiest)**

```bash
gcloud auth application-default login --no-launch-browser
```

Prints a URL. Open it on your laptop, sign in, paste the verification code back. Creates `/root/.config/gcloud/application_default_credentials.json`.

**Option B: Copy ADC from laptop (faster if you re-auth often)**

On your laptop:
```bash
scp -P <pod-ssh-port> -i ~/.ssh/<your-key> \
  ~/.config/gcloud/application_default_credentials.json \
  root@<pod-ip>:/root/.config/gcloud/
```

Then on the pod, `chmod 600 /root/.config/gcloud/application_default_credentials.json`.

### Step 6c: Set the quota project

ADC logins don't carry a project. Without this step, the `google-genai` SDK will warn about "authenticated without a quota project" on every call and may silently fall back to a shared quota pool:

```bash
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
```

### Step 6d: Persist GCP env vars to `~/.runpod_env`

**Avoid heredocs when pasting over SSH** — terminal paste buffering often eats the closing `EOF` and leaves you stuck at a `>` continuation prompt. Use individual `echo >> ...` lines instead (replace `YOUR_PROJECT_ID`):

```bash
echo 'export GOOGLE_APPLICATION_CREDENTIALS=/root/.config/gcloud/application_default_credentials.json' >> ~/.runpod_env
echo 'export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID' >> ~/.runpod_env
echo 'export GOOGLE_CLOUD_LOCATION=us-central1' >> ~/.runpod_env
echo 'export GOOGLE_GENAI_USE_VERTEXAI=true' >> ~/.runpod_env
echo 'export VERTEXAI_PROJECT=YOUR_PROJECT_ID' >> ~/.runpod_env
echo 'export VERTEXAI_LOCATION=us-central1' >> ~/.runpod_env
source ~/.runpod_env
echo "project: $GOOGLE_CLOUD_PROJECT"
```

## Step 7: Smoke test Vertex AI from the pod

**Use a single-line `python3 -c` form** — multi-line Python pasted into an SSH shell often picks up leading whitespace from the terminal and blows up with `IndentationError`. Semicolons avoid the trap entirely:

```bash
python3 -c 'from google import genai; c=genai.Client(); r=c.models.generate_content(model="gemini-2.5-flash", contents="Say hi in 3 words."); print("Gemini response:", r.text)'
```

**Expected**: a short response like `Hey there, friend.`. If `DefaultCredentialsError`, re-check Step 6b. If a quota warning still appears, re-check Step 6c.

## Step 8: Get the kt scripts onto the pod

The kt is currently a local-only repo (no GitHub remote), so copy `scripts/` over via `scp` from the laptop. Run on the **laptop**:

```bash
ssh root@<pod-ip> -p <pod-ssh-port> -i ~/.ssh/<your-key> 'mkdir -p /workspace/molmo-video-analyzer-kt/scripts'
scp -P <pod-ssh-port> -i ~/.ssh/<your-key> \
  ~/Projects/molmo-video-analyzer-kt/scripts/*.py \
  root@<pod-ip>:/workspace/molmo-video-analyzer-kt/scripts/
```

Note: `rsync` is **not installed** on the RunPod pytorch base image. Either use `scp` (as above) or `apt-get install -y rsync` on the pod first.

Verify the schema imports cleanly on the pod:

```bash
source /workspace/.venv-mvakt/bin/activate
python3 -c 'import sys; sys.path.insert(0, "/workspace/molmo-video-analyzer-kt/scripts"); from schema import VideoAnalysis, VideoAnalysisAnswerFirst; print("schema OK:", VideoAnalysis.__name__, VideoAnalysisAnswerFirst.__name__)'
```

**Expected**: `schema OK: VideoAnalysis VideoAnalysisAnswerFirst`.

**When the kt eventually gets a GitHub remote**: replace the scp with `git clone https://github.com/Alberto-Codes/molmo-video-analyzer-kt.git` inside `/workspace`.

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
- [ ] `hf auth whoami` succeeds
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

- `2026-04-10 22:20` | `/proc/1/environ` lines have `KEY=VALUE` without `export`, so `source ~/.runpod_env` set shell vars but didn't export to child processes — `hf download` ignored `HF_HOME` and dumped 67 GB into `/root/.cache/huggingface` before being caught. | Added `sed 's/^\([A-Z_]*\)=/export \1=/'` to Step 2. Recovery: `tmux kill-session -t hf-dl && rm -rf /root/.cache/huggingface && <redo Step 2> && <restart Step 5>`. Lost ~3 min.
- `2026-04-10 22:23` | `huggingface-cli whoami` and `huggingface-cli download` are deprecated in `huggingface_hub` 1.x. The new `hf` CLI doesn't auto-pick up `HF_TOKEN` either — `hf auth whoami` returns "Not logged in" on a fresh session. | Step 4 now does `hf auth login --token "$HF_TOKEN" --add-to-git-credential` explicitly. All `huggingface-cli download` calls in Step 5 switched to `hf download`.
- `2026-04-10 22:24` | `tmux` is not pre-installed on `runpod/pytorch` base image and the apt package index is stale, so `apt-get install -y tmux` fails with `Unable to locate package`. | Step 5 now runs `apt-get update && apt-get install -y tmux` up front.
- `2026-04-10 22:45` | `gcloud` is not pre-installed on `runpod/pytorch`. | Added Step 6a with the `curl | bash` install script.
- `2026-04-10 22:47` | Heredoc-style `cat >> ~/.runpod_env <<'EOF' ... EOF` fails in pasted SSH terminals — the closing `EOF` often isn't detected as a line terminator and the shell hangs at a `>` continuation prompt, Ctrl-C throws away the whole block. | Step 6d switched to one-echo-per-line form. Each `echo >> file` is self-contained so paste buffering can't orphan it.
- `2026-04-10 22:48` | Multi-line `python3 -c "..."` pasted into an SSH shell picks up leading whitespace from the terminal's paste handling and throws `IndentationError: unexpected indent`. | Step 7 rewritten as a single-line form with semicolons.
- `2026-04-10 22:50` | ADC authenticated via `gcloud auth application-default login` doesn't carry a quota project — `google-genai` warns on every call and may fall back to a shared pool. | Added Step 6c (`gcloud auth application-default set-quota-project`).
- `2026-04-10 22:51` | `rsync` is also not pre-installed on `runpod/pytorch`, breaking the most obvious "sync kt scripts to the pod" one-liner. | Step 8 uses `scp` instead (and notes the `apt-get install rsync` escape hatch).
- `2026-04-10 22:52` | The kt has no GitHub remote yet — `git clone` from Step 8 won't work as originally written. | Step 8 rewritten to `scp` the `scripts/` directory from the laptop, with a note to swap back to `git clone` when the remote is created.
