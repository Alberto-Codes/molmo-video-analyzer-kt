---
title: "direnv + GCP ADC setup (laptop)"
type: runbook
tags: [runbook, direnv, gcp, vertex-ai, adc, laptop-setup]
created: 2026-04-10
updated: 2026-04-10
sources: [gemini-video-api-docs]
---

# direnv + GCP ADC setup (laptop)

**Purpose**: establish laptop-side credentials for Vertex AI (Gemini) + HuggingFace (gated models) before any RunPod work. Uses direnv for per-directory env var management, as documented in the [kt's CLAUDE.md](../../CLAUDE.md) scope.

**Runs on**: Alberto's laptop, once (re-run when GCP project or API keys change).

**Time**: ~10 minutes if `gcloud` is already installed and authenticated; ~20 minutes otherwise.

## Prerequisites

- `direnv` installed (`brew install direnv` on macOS, `dnf install direnv` on Fedora/Bazzite)
- `direnv` hooked into your shell (`eval "$(direnv hook bash)"` or equivalent in `.bashrc` / `.zshrc`)
- `gcloud` CLI installed (`brew install google-cloud-sdk` on macOS)
- GCP project with Vertex AI API enabled
- GCP account with permissions to use Vertex AI Gemini models (Project Owner, or `roles/aiplatform.user`)
- HuggingFace account with accepted license for:
  - `allenai/Molmo2-8B` (Apache 2.0, but may need sign-in for download throughput)
  - `google/gemma-4-26B-A4B-it` (Apache 2.0, requires license acceptance)
  - `google/gemma-4-31B-it` (Apache 2.0, requires license acceptance)

## Step 1: Authenticate gcloud (Application Default Credentials)

```bash
gcloud auth application-default login
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
```

The first command opens a browser, you sign in, and a service account key is written to:

```
~/.config/gcloud/application_default_credentials.json
```

The **set-quota-project step is mandatory** (2026-04-10 discovery). Without it, every Vertex AI call through `google-genai` logs a warning:

```
UserWarning: Your application has authenticated using end user credentials from Google
Cloud SDK without a quota project. You might receive a "quota exceeded" or "API not
enabled" error.
```

The call still works, but it falls back to a shared quota pool and can 429 unpredictably. Setting an explicit quota project uses the named project's Vertex AI quota and kills the warning.

Verify the file exists:

```bash
ls -l ~/.config/gcloud/application_default_credentials.json
```

**Expected**: file exists with `rw-------` (600) permissions. If permissions are wider, tighten them:

```bash
chmod 600 ~/.config/gcloud/application_default_credentials.json
```

## Step 2: Set the GCP project and location

```bash
# Set the active project
gcloud config set project YOUR_PROJECT_ID

# Verify
gcloud config get-value project
```

**Expected**: your project ID.

Enable Vertex AI API if not already enabled:

```bash
gcloud services enable aiplatform.googleapis.com
```

Check:

```bash
gcloud services list --enabled --filter="name:aiplatform.googleapis.com"
```

**Expected**: `aiplatform.googleapis.com` in the list.

## Step 3: Create / populate `.envrc` in the kt directory

```bash
cd /var/home/Alberto-Codes/Projects/molmo-video-analyzer-kt
cp .envrc.example .envrc
```

Then edit `.envrc` to fill in the real values:

```bash
# HuggingFace — gated models (Gemma 4 requires license acceptance)
export HF_TOKEN=hf_REPLACE_ME_WITH_REAL_TOKEN

# Gemini via Vertex AI (Path B from .envrc.example)
export GOOGLE_APPLICATION_CREDENTIALS="$HOME/.config/gcloud/application_default_credentials.json"
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID
export GOOGLE_CLOUD_LOCATION=us-central1     # or global, depending on your region
export GOOGLE_GENAI_USE_VERTEXAI=true         # for google-genai SDK
export VERTEXAI_PROJECT=$GOOGLE_CLOUD_PROJECT # for LiteLLM
export VERTEXAI_LOCATION=$GOOGLE_CLOUD_LOCATION # for LiteLLM

# Study dirs
export STUDY_DATA_DIR="$PWD/raw/datasets"
export STUDY_OUTPUT_DIR="$PWD/raw/model-outputs"
```

**Important**: LiteLLM uses `VERTEXAI_PROJECT` / `VERTEXAI_LOCATION` (its own naming), NOT `GOOGLE_GENAI_USE_VERTEXAI`. That env var is for the `google-genai` SDK specifically. We export both for safety since we may use both SDKs.

## Step 4: Allow the `.envrc`

```bash
direnv allow
```

**Expected output**:
```
direnv: loading .envrc
direnv: export +GOOGLE_APPLICATION_CREDENTIALS +GOOGLE_CLOUD_LOCATION ... (etc)
```

If you see no output, check `direnv status`.

## Step 5: Verify the environment

```bash
echo "HF_TOKEN: ${HF_TOKEN:0:8}... (hidden)"
echo "GOOGLE_CLOUD_PROJECT: $GOOGLE_CLOUD_PROJECT"
echo "GOOGLE_APPLICATION_CREDENTIALS: $GOOGLE_APPLICATION_CREDENTIALS"
echo "VERTEXAI_PROJECT: $VERTEXAI_PROJECT"
```

**Expected**: all four variables set, HF_TOKEN prefixed with `hf_`, project ID matches what you set in gcloud.

## Step 6: Smoke test Vertex AI access

Quick test that ADC actually works for Vertex AI Gemini:

```bash
python3 -c "
from google import genai
client = genai.Client()
response = client.models.generate_content(
    model='gemini-2.5-flash',
    contents='Say hi in 3 words.',
)
print('RESPONSE:', response.text)
"
```

**Expected**: three-word response from Gemini 2.5 Flash. If this works, Vertex AI access is confirmed.

**Common failures**:
- `DefaultCredentialsError` → `gcloud auth application-default login` wasn't run or ADC file is at wrong path
- `PermissionDenied: Vertex AI API has not been used in project X` → `gcloud services enable aiplatform.googleapis.com`
- `ResourceExhausted: Quota exceeded` → check Vertex AI Gemini quotas in GCP console

## Step 7: Smoke test HuggingFace access

```bash
python3 -c "
from huggingface_hub import HfApi
api = HfApi(token='$HF_TOKEN')
me = api.whoami()
print('HF user:', me['name'])
print('HF auth OK')
"
```

**Expected**: your HF username printed.

Then test you can access the gated Gemma 4 model metadata:

```bash
python3 -c "
from huggingface_hub import HfApi
api = HfApi(token='$HF_TOKEN')
info = api.model_info('google/gemma-4-26B-A4B-it')
print('Gemma 4 26B A4B accessible:', info.id)
"
```

**Expected**: `Gemma 4 26B A4B accessible: google/gemma-4-26B-A4B-it`

**If `401` or `403`**: go to `https://huggingface.co/google/gemma-4-26B-A4B-it` in a browser, accept the license, and retry.

## Troubleshooting

- **direnv not auto-loading**: make sure the direnv hook is in your shell rc file. Check with `type direnv` — should show a function, not just the binary.
- **ADC path wrong on Linux**: might be `$XDG_CONFIG_HOME/gcloud/application_default_credentials.json` if you've set XDG_CONFIG_HOME non-default.
- **`gcloud` not found**: install via `brew install google-cloud-sdk` (macOS) or follow https://cloud.google.com/sdk/docs/install
- **LiteLLM uses different env vars**: LiteLLM reads `VERTEXAI_PROJECT` / `VERTEXAI_LOCATION`, not `GOOGLE_CLOUD_PROJECT`. We set both for safety.

## What this runbook does NOT do

- **Does NOT create a GCP service account** — ADC via `gcloud auth application-default login` uses your personal credentials. For CI/CD, use a dedicated service account JSON key.
- **Does NOT set up GCS buckets** — video clips in the psai dataset live on HuggingFace; we pass them to Gemini via HTTPS URLs or inline base64. No GCS needed for the study.
- **Does NOT install Python packages** — those happen on the RunPod pod, not the laptop. See `02-runpod-pod-bootstrap.md`.

## Next runbook

→ `02-runpod-pod-bootstrap.md` — on RunPod, after you've spun up a pod. This runbook's env vars need to travel to the pod (HF_TOKEN via template config, GCP ADC via file copy or re-auth on the pod).

## Discoveries log

_Append entries here as issues are found during execution. Format: `YYYY-MM-DD HH:MM | discovery | mitigation`._

- (empty — first execution pending)
