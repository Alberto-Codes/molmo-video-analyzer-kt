---
title: "Laptop development alternative (RTX 4090)"
type: runbook
tags: [runbook, laptop, rtx-4090, uv-venv, local-dev]
created: 2026-04-10
updated: 2026-04-10
---

# Laptop dev alternative

**Purpose**: run the smoke test and fast-iteration development on the local RTX 4090 instead of RunPod. The study's full run should still use RunPod (for consistent methodology and because Gemma 4-31B doesn't fit on 24 GB), but the **smoke test is the most iteration-heavy step** — debugging vLLM multimodal+structured output failures against a 5-clip sample on a local 4090 is dramatically faster than spinning up pods for each iteration.

**Applicability**: Alberto's Bazzite laptop with RTX 4090 24 GB. Anyone else: run `02-runpod-pod-bootstrap.md` instead.

## What fits on the 4090

| Model | Fits? | Config |
|---|---|---|
| **Molmo 2-8B** | ✅ | BF16, ~16 GB weights + KV cache + activations fits |
| **Molmo 2-4B** | ✅ | BF16, ~8 GB |
| **Gemma 4-E4B** | ✅ | BF16, ~16 GB |
| **Gemma 4-26B A4B** (BF16) | ❌ | 50 GB weights, won't fit |
| **Gemma 4-26B A4B** (AWQ 4-bit) | ✅ | `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` is already in the local HF cache — ~15 GB |
| **Gemma 4-31B dense** (BF16) | ❌ | 61 GB, needs H100 |
| **Gemma 4-31B dense** (4-bit) | ⚠️ | ~18 GB weights + KV + activations is borderline at 24 GB — test empirically |
| **Gemini (all variants)** | ✅ (API) | Vertex AI call, no local GPU |

**Practical laptop plan**:
- Molmo 2-8B locally (BF16)
- Gemma 4-26B A4B AWQ 4-bit locally (uses the cached `cyankiwi` quant)
- Gemma 4-31B on RunPod (can't fit at BF16 on 24 GB)
- Gemini via Vertex AI API (no serving needed)

## Prerequisites

- **Hardware**: RTX 4090 (or any ≥16 GB CUDA GPU). Check: `nvidia-smi`
- **OS**: Linux with NVIDIA driver ≥ 535 (current: Bazzite 43 with driver 595)
- **Python**: system has `uv` installed via Homebrew. System python is 3.14.3 which is too new for some wheels — we use `uv` to pin to 3.12.
- **Existing HF cache**: `~/.cache/huggingface/hub/` already has Molmo 2-8B and `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`. No download needed.
- **Bazzite / rpm-ostree caveat**: system python is immutable; PEP 668 blocks `pip install`. Use `uv venv` always — never `pip install --break-system-packages` for this project.
- **Disk**: 96 GB free. Don't download Gemma 4-31B locally (61 GB) — reserve for RunPod.

## Step 1: Create the study's uv venv

**Use the same env definition** as the RunPod runbook (step 3 of `02-runpod-pod-bootstrap.md`), just on the laptop:

```bash
cd /var/home/Alberto-Codes/Projects/molmo-video-analyzer-kt
uv venv .venv --python 3.12
source .venv/bin/activate
```

**Verify the venv**:
```bash
which python  # should be /var/home/Alberto-Codes/Projects/molmo-video-analyzer-kt/.venv/bin/python
python --version  # Python 3.12.x
```

## Step 2: Install the study's packages

```bash
uv pip install --upgrade pip

# Core
uv pip install vllm>=0.8.0
uv pip install "transformers>=5.5.0" accelerate torchvision torchcodec
uv pip install "litellm>=1.60.0" google-cloud-aiplatform google-genai
uv pip install pandas pyarrow datasets
uv pip install "pydantic>=2.9.0"
uv pip install "huggingface_hub[hf_transfer]" hf_transfer
uv pip install scipy scikit-learn
uv pip install openai
```

**Note**: vLLM on the laptop's CUDA 13.2 / driver 595 environment matches the RunPod pod exactly — we validated this stack in the sibling `../vllm-kt` TQ throughput benchmark session.

## Step 3: Verify GPU + CUDA

```bash
python -c "import torch; print('torch', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

**Expected**:
```
torch 2.11.0+cu130  (or similar)
CUDA available: True
Device: NVIDIA GeForce RTX 4090
```

## Step 4: Free up GPU memory before serving

KDE / Plasma uses ~4-6 GB of VRAM at idle on Bazzite. You have three options:

### Option A: Switch to a TTY and kill the graphical session (most VRAM available)

```bash
# Ctrl+Alt+F3 to switch to tty3
sudo systemctl isolate multi-user.target  # kills KDE

# In the TTY:
source /var/home/Alberto-Codes/Projects/molmo-video-analyzer-kt/.venv/bin/activate
cd /var/home/Alberto-Codes/Projects/molmo-video-analyzer-kt
# ... run vLLM serve ...

# When done, to restore KDE:
sudo systemctl isolate graphical.target
```

**Frees**: ~4-6 GB. Gives you 22+ GB usable for the model.

### Option B: Keep KDE, accept ~20 GB usable

Just run in a regular terminal. You lose some KV cache headroom but Molmo 2-8B and Gemma 4-26B AWQ both fit comfortably at ~20 GB ceiling.

### Option C: Close all non-essential GPU-using applications

Browser, VS Code with GPU acceleration, video players. Close them all:

```bash
# Show what's using VRAM
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

Kill anything non-essential before running vLLM.

**Recommendation for the smoke test**: Option B is fine — the smoke test only uses ~12-16 GB per model. Reserve Option A for the full harness run if KV cache headroom becomes an issue.

## Step 5: Point the HF cache at the existing downloads

The laptop's HF cache is at `~/.cache/huggingface` (default) and already has 252 GB of content including Molmo 2-8B, Gemma 4-26B A4B (BF16 + AWQ), and the psai dataset.

**No env override needed** — the default HF cache location is what all the tools use by default. Verify:

```bash
echo "HF cache: ${HF_HOME:-$HOME/.cache/huggingface}"
du -sh ~/.cache/huggingface
ls ~/.cache/huggingface/hub/ | head -20
```

**Expected**: shows ~252 GB cache with the models we need.

**Do NOT set `HF_HOME=/workspace/hf`** on the laptop — that's RunPod-specific. On the laptop we use the default `~/.cache/huggingface`.

## Step 6: Set up Vertex AI auth

Same as `01-direnv-gcp-setup.md` — direnv activates automatically when you `cd` into the kt directory, if you've run `direnv allow` after creating `.envrc`.

Verify:
```bash
env | grep -E "^(GOOGLE|VERTEX|HF_TOKEN)" | head
```

Should show `GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_CLOUD_PROJECT`, `VERTEXAI_PROJECT`, and `HF_TOKEN` (redacted).

## Step 7: Smoke-test Vertex AI from the laptop

```bash
python -c "
from google import genai
client = genai.Client()
resp = client.models.generate_content(
    model='gemini-2.5-flash',
    contents='Say hi in 3 words.',
)
print('Gemini:', resp.text)
"
```

**Expected**: three-word response.

## Which runbooks apply after this?

Once the laptop environment is set up, the remaining runbooks **all work on the laptop** with minor adjustments for the Gemma 4-31B step:

- **`03-dataset-sampling.md`** — the psai dataset is already cached; just point the script at `~/.cache/huggingface/hub/datasets--anaisleila--computer-use-data-psai/`
- **`04-vllm-serving.md`** — serve Molmo 2-8B on port 8000, Gemma 4-26B AWQ on port 8001. **Skip Gemma 4-31B** (run it on RunPod via the `02-runpod-pod-bootstrap.md` path instead)
- **`05-smoke-test.md`** — run locally against the two local models + Gemini API
- **`06-harness-execution.md`** — run the first two models locally, pause, spin up a RunPod pod, run Gemma 4-31B there, merge results
- **`07-judge-scoring.md`** — run locally (just Vertex AI API calls)

**Alternative**: run everything on RunPod for consistency. The laptop path is optional, meant for fast iteration on the smoke test.

## Hybrid execution plan

**Recommended**: run the smoke test on the laptop, then run the full study on RunPod. This minimizes pod cost during the debug-heavy smoke test phase while keeping the final data collection on a reproducible cloud environment.

1. Laptop: runbooks 01 → 02a (this) → 03 → 04 (skip Gemma 4-31B) → 05 smoke test
2. Pod: runbook 02 (RunPod bootstrap) → 04 (all three models) → 06 harness execution → 07 judge scoring

**Or full local if disk space and time permit**: runbooks 01 → 02a → 03 → 04 (skip 31B) → 05 → 06 (2 of 3 models) → pod for 31B only → merge → 07 judge scoring.

**Or full RunPod**: runbooks 01 → 02 → 03 → 04 (all 3 models) → 05 → 06 → 07. Simplest, most reproducible, highest cost (~$10-15 pod time).

Call it based on budget and time.

## Checklist

- [ ] `uv venv .venv` created at kt root, Python 3.12
- [ ] vllm, transformers ≥5.5, litellm, google-genai, pydantic, torchcodec installed
- [ ] `python -c "import torch; print(torch.cuda.is_available())"` → True
- [ ] `nvidia-smi` shows 4090 with ≤ 6 GB used (i.e. KDE idle usage)
- [ ] HF cache has Molmo 2-8B, Gemma 4-26B A4B AWQ, and psai dataset
- [ ] Vertex AI smoke test returns a response
- [ ] `direnv` is loaded when you `cd` into the kt directory

**All ticked?** → `03-dataset-sampling.md`

## Troubleshooting

- **vLLM install fails on Python 3.14**: make sure the venv is Python 3.12 (`uv venv .venv --python 3.12`), not system python.
- **Gemma 4-26B AWQ load error**: the `cyankiwi` quant may need a specific `autoawq` version. `uv pip install autoawq` if missing.
- **vLLM OOM on Molmo 2-8B**: close the graphical session (Option A) or lower `--gpu-memory-utilization` to 0.85.
- **Weights still downloading despite cache**: check that `HF_HOME` is NOT set (should use default `~/.cache/huggingface` on laptop). If it IS set, `unset HF_HOME` or remove from `.envrc`.
- **KDE crashes when vLLM consumes most VRAM**: use Option A (TTY + `isolate multi-user.target`) for the full run.

## Discoveries log

- (empty — first execution pending)
