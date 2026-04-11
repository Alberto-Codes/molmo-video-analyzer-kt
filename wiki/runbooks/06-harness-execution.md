---
title: "Full harness execution: 20 tasks / 48 chunks × 5 models"
type: runbook
tags: [runbook, harness, full-run, vlm-comparison]
created: 2026-04-10
updated: 2026-04-10
execution_log: [2026-04-10 first-pass-complete]
---

> **✅ FIRST PASS EXECUTED 2026-04-10 evening.** 240/240 successful inference calls across 5 models, zero errors. Actual execution differed from the pre-written script in this runbook — the real scripts live at `scripts/run_harness.py` (LiteLLM → `hosted_vllm/` for the 3 open models) and `scripts/run_gemini_harness.py` (google-genai direct for the 2 Gemini targets, bypassing LiteLLM which silently drops video for Vertex AI). Key differences from the original design:
>
> - **Chunk iteration**, not flat clip iteration. Loop is `for task in manifest["tasks"]: for chunk in task["chunks"]:` — 48 chunks from 20 tasks, not 20 flat clips. The task stays the statistical unit via post-hoc mean aggregation.
> - **Free-form output** (no `response_format`), per runbook 05's descope discoveries. Molmo 2's structured output on video was format-taxed into nonsense ("Open Interpreter" misidentification) in the spot-check.
> - **Two scripts, not one**. `run_harness.py` handles vLLM targets via LiteLLM; `run_gemini_harness.py` handles Gemini targets via google-genai direct (LiteLLM's Vertex AI adapter silently drops `video_url` content — `prompt_tokens: 17` with no video processed).
> - **Gemini 2.5 Flash thinking disabled** (`thinking_budget=0`), else reasoning tokens eat the 2500-token budget and truncate text output to ~45 tokens.
> - **Gemini 2.5 Pro requires dynamic thinking** (`thinking_budget=-1`), else `INVALID_ARGUMENT`. Substituted in for Gemini 3.x which was 404 on `<GCP_PROJECT_ID>` in all regions tested.
> - **RunPod-only**, not the hybrid laptop+pod design. Whole run from a single H100 session. ~$13 total pod+API cost vs the original $11-17 estimate.
> - **Port assignments**: Molmo 2 on 8000, Gemma 4-26B A4B on 8010, Gemma 4-31B on 8020. Port 8001 is reserved by RunPod nginx.
> - **Results**: 240 rows in `raw/model-outputs/first-pass/{molmo2-8b, gemma4-26b-a4b, gemma4-31b, gemini-2.5-flash, gemini-2.5-pro}-full.parquet`. Full summary + findings in the [study page Results section](../studies/vlm-computer-use-comparison.md#results-first-pass--2026-04-10).
>
> The script sketch below is retained as the pre-execution design for reference. For the actual production loop, read `scripts/run_harness.py` and `scripts/run_gemini_harness.py` directly.

# Full harness execution

**Purpose**: run the full VLM comparison study on all 20 tasks (expanded to 48 60-second chunks) against all 5 model variants. This is the data-collection step.

**Runs on**: RunPod H100 for all 3 open models sequentially. Gemini API runs concurrently from any process with Vertex AI ADC — no GPU.

**Time (first-pass actual)**: ~30 min per open model (Molmo 2 30.5 min, Gemma 26B 25.5 min, Gemma 31B 22.2 min), ~8.5 min Gemini Flash, ~20.8 min Gemini Pro. Total wall time ~1.8 hours including model swaps.

**Cost (first-pass actual)**: ~$13 (H100 ~3 hrs @ $3/hr + Vertex AI Gemini ~$2).

**Prerequisites**:
- Runbook 05 (smoke test) — **descoped** for the first pass, replaced by a 3-call spot check
- Chosen output format locked in (structured reasoning-first by default, or fallback path)
- vLLM servers running for whichever models are being run in this pass

## The 5 model variants

| # | Model | Via | Hosted on |
|---|---|---|---|
| 1 | Molmo 2-8B | `hosted_vllm/allenai/Molmo2-8B` | Laptop (port 8000) or RunPod |
| 2 | Gemma 4-26B A4B MoE | `hosted_vllm/google/gemma-4-26B-A4B-it` | Laptop (AWQ variant) or RunPod |
| 3 | Gemma 4-31B dense | `hosted_vllm/google/gemma-4-31B-it` | **RunPod only** (won't fit on 4090) |
| 4 | Gemini 2.5 Flash | `vertex_ai/gemini-2.5-flash` | Vertex AI API |
| 5 | Gemini 3.1 Pro (preview) | `vertex_ai/gemini-3-1-pro` | Vertex AI API |

**Note**: Gemini 2.5 Pro is NOT in the target list — it's the judge model in runbook 07. Using it as both a target and a judge would introduce self-preference bias.

## Hybrid execution plan (laptop + RunPod)

**Phase A (laptop)**: run variants 1, 2, 4, 5 on the 4090 + Vertex AI
1. Serve Molmo 2-8B on localhost:8000
2. Serve Gemma 4-26B A4B AWQ on localhost:8001
3. Run harness for variants 1, 2, 4, 5 (80 calls total)
4. Checkpoint results to `raw/model-outputs/first-pass/raw-responses-partial.parquet`

**Phase B (RunPod)**: spin up pod, run Gemma 4-31B only
1. Pod setup per runbook 02 (RunPod bootstrap)
2. Serve Gemma 4-31B on port 8002
3. Run harness for variant 3 only (20 calls)
4. Save results to `raw/model-outputs/first-pass/raw-responses-31b.parquet`

**Phase C (laptop)**: merge
1. Concatenate the two parquets
2. Save merged as `raw/model-outputs/first-pass/raw-responses.parquet`
3. Proceed to runbook 07 (judge scoring)

## All-RunPod alternative

Simpler: skip the laptop step entirely. Spin up a single long-lived RunPod session, run all 5 variants on it sequentially (serve one model, run 20 clips, stop server, serve next model, repeat). Total pod time ~2-3 hours, ~$8-10.

**Trade-off**: laptop phase A is free and faster for iteration, but introduces environment-inconsistency between phase A and phase B. RunPod-only is cleaner for the final data even though it costs more.

**Recommendation**: if the smoke test passed clean, go all-RunPod for the final run (single environment, one set of results, fewer merge bugs). Reserve laptop mode for re-runs and debugging.

## The harness scripts — what actually runs

The first pass uses **two harness scripts**, split by provider family:

- **`scripts/run_harness.py`** — handles all three `hosted_vllm/` targets (Molmo 2-8B, Gemma 4-26B A4B, Gemma 4-31B). Uses LiteLLM with `video_url` content type pointing at `file://` URIs. Verified: LiteLLM passes `video_url` cleanly to `hosted_vllm/` providers.
- **`scripts/run_gemini_harness.py`** — handles `vertex_ai/` Gemini targets (2.5 Flash, 2.5 Pro). Uses `google-genai` direct with `types.Part(inline_data=types.Blob(mime_type="video/mp4", data=video_bytes))` because **LiteLLM's `vertex_ai/` adapter silently drops video content** — verified empirically: returns `prompt_tokens: 17` with no video processed and no error raised. See [entities/litellm.md](../entities/litellm.md).

Both scripts iterate `manifest["tasks"][*].chunks[*]` (48 chunks from 20 tasks) and write one parquet per model run with columns: `task_id, unique_data_id, category, difficulty, chunk_idx, chunk_path, start_sec, end_sec, events_in_window, model, output, prompt_tokens, completion_tokens, latency_s, error`. Both save incrementally after each row so a crash loses at most one in-flight result.

### Key design choices embedded in the scripts

**Prompt** (identical across all 5 models, free-form not structured per runbook 05 descope):

```
You are analyzing a screen recording of a user performing a computer task.

Describe what happens in this video in detail. Include:
1. Application and environment
2. Text visible on screen
3. User actions in order with approximate timestamps
4. UI state changes
5. Apparent overall goal

Be precise and grounded in what you actually see. Do not speculate beyond the
visual evidence. If text is too small to read, say so explicitly rather than
guessing.
```

**Sampling / generation config**:
- `temperature=0.0` across all models
- `max_tokens=1200` for vLLM targets (Molmo 2 / Gemma) — Molmo 2 hits the cap often, Gemma rarely
- `max_tokens=2000` for Gemini 2.5 Flash
- `max_tokens=3000` for Gemini 2.5 Pro (room for text + thinking overhead)
- **`thinking_budget=0` on Gemini 2.5 Flash** — required, else reasoning tokens eat the budget and text truncates at ~45 tokens
- **`thinking_budget=-1` on Gemini 2.5 Pro** — required, `thinking_budget=0` is rejected with `INVALID_ARGUMENT`

**Video transport**:
- **vLLM path**: `{"type": "video_url", "video_url": {"url": "file:///workspace/.../chunk.mp4"}}`. vLLM reads the file server-side inside the `--allowed-local-media-path` mount and handles decoding + frame sampling internally. **No client-side frame extraction** — unlike the original design which pre-decoded with torchcodec and sent individual image_url blocks.
- **Gemini path**: `types.Part(inline_data=types.Blob(mime_type="video/mp4", data=video_bytes))` — raw MP4 bytes embedded in the request. Gemini decodes server-side.

**Events not used during inference.** Events are ground truth for the judge (runbook 07), not model input. Models see only the chunk MP4 and the prompt. This makes the harness deterministic per `(chunk_path, model, temperature)` and enables the judge to score descriptions against events without information leakage.

### Running the vLLM harness

```bash
source /workspace/.venv-mvakt/bin/activate
cd /workspace/molmo-video-analyzer-kt

# Serve Molmo 2 per runbook 04, then:
python3 scripts/run_harness.py \
    --model hosted_vllm/allenai/Molmo2-8B \
    --api-base http://127.0.0.1:8000/v1 \
    --out molmo2-8b-full.parquet \
    --max-tokens 1200

# Stop Molmo 2 serve, start Gemma 26B on 8010, then:
python3 scripts/run_harness.py \
    --model hosted_vllm/google/gemma-4-26B-A4B-it \
    --api-base http://127.0.0.1:8010/v1 \
    --out gemma4-26b-a4b-full.parquet \
    --max-tokens 1200

# Stop Gemma 26B, start Gemma 31B on 8020, then:
python3 scripts/run_harness.py \
    --model hosted_vllm/google/gemma-4-31B-it \
    --api-base http://127.0.0.1:8020/v1 \
    --out gemma4-31b-full.parquet \
    --max-tokens 1200
```

Per-model wall time on H100 (first-pass actual): Molmo 2-8B ~30.5 min, Gemma 4-26B A4B ~25.5 min, Gemma 4-31B dense ~22.2 min. Total ~78 min plus ~15 min for serve swaps.

### Running the Gemini harness

No GPU needed. Can run from the laptop concurrently with the pod serving open models.

```bash
source .venv-kt/bin/activate   # laptop venv with google-genai installed
export GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/gcloud/application_default_credentials.json
export GOOGLE_CLOUD_PROJECT=<GCP_PROJECT_ID>
export GOOGLE_CLOUD_LOCATION=us-central1
export GOOGLE_GENAI_USE_VERTEXAI=true

# Gemini 2.5 Flash — thinking disabled
python3 scripts/run_gemini_harness.py \
    --model gemini-2.5-flash \
    --out gemini-2.5-flash-full.parquet \
    --max-tokens 2000 \
    --thinking-budget 0

# Gemini 2.5 Pro — dynamic thinking required (budget=0 is rejected)
python3 scripts/run_gemini_harness.py \
    --model gemini-2.5-pro \
    --out gemini-2.5-pro-full.parquet \
    --max-tokens 3000 \
    --thinking-budget -1
```

First-pass wall time: Flash ~8.5 min, Pro ~20.8 min.

**Gemini 3.x note**: the first-pass target was `gemini-3-1-pro-preview` but every variant returned 404 on `<GCP_PROJECT_ID>` in both `us-central1` and `global`. Substituted 2.5 Pro. When Gemini 3.x is broadly available, bump the `--model` arg and re-run just the Gemini target columns (~30 min + API cost, no pod needed).

<!-- STALE REFERENCE SKETCH BELOW — retained for historical context, do NOT use -->
<details>
<summary>Original pre-execution script sketch (stale, do not use — conflicts with the scripts above)</summary>

```python
#!/usr/bin/env python
"""Full harness runner for the VLM computer-use comparison study."""
import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Optional

import litellm
import pandas as pd
import torchcodec.decoders as decoders
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from schema import VideoAnalysis, parse_freeform_to_video_analysis

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

NUM_FRAMES_PER_CLIP = 32
MAX_TOKENS = 2048
TEMPERATURE = 0


def build_models(phase: str) -> list:
    """Return the model list based on phase. Override LOCAL_VLLM_BASE if needed."""
    LOCAL_VLLM_BASE = "http://localhost:8000/v1"
    GEMMA_VLLM_BASE = "http://localhost:8001/v1"
    GEMMA31B_VLLM_BASE = "http://localhost:8002/v1"

    all_models = [
        {
            "name": "molmo2-8b",
            "family": "vllm_open",
            "litellm_model": "hosted_vllm/allenai/Molmo2-8B",
            "api_base": LOCAL_VLLM_BASE,
            "api_key": "EMPTY",
        },
        {
            "name": "gemma4-26b-a4b",
            "family": "vllm_open",
            "litellm_model": "hosted_vllm/google/gemma-4-26B-A4B-it",
            "api_base": GEMMA_VLLM_BASE,
            "api_key": "EMPTY",
        },
        {
            "name": "gemma4-31b",
            "family": "vllm_open",
            "litellm_model": "hosted_vllm/google/gemma-4-31B-it",
            "api_base": GEMMA31B_VLLM_BASE,
            "api_key": "EMPTY",
        },
        {
            "name": "gemini-2.5-flash",
            "family": "vertex_gemini",
            "litellm_model": "vertex_ai/gemini-2.5-flash",
        },
        {
            "name": "gemini-3.1-pro",
            "family": "vertex_gemini",
            "litellm_model": "vertex_ai/gemini-3-1-pro",
        },
    ]

    if phase == "laptop":
        return [m for m in all_models if m["name"] != "gemma4-31b"]
    elif phase == "runpod-31b-only":
        return [m for m in all_models if m["name"] == "gemma4-31b"]
    else:  # phase == "all"
        return all_models


SYSTEM_PROMPT = """You are analyzing a screen recording of a user interacting with a computer. Produce a structured description of each distinct user action.

For each step, emit (in this order):
- id: 1-indexed sequential
- start / end: MM:SS timestamps
- description: one sentence explaining what happened
- intent: why the user did this
- observed_state: what the UI looked like before (precondition)
- expected_outcome: what should happen after (postcondition)
- action: {type, target, value}

Action type must be one of: click, double_click, right_click, type, key, scroll, drag, hover, navigate, launch_app, wait, read, verify, other.

Target must have a 'kind' (element, coordinate, app, url, keyboard, region) plus either a 'label' (human-readable description) or 'coordinate' ([x, y] pixels) — both preferred.

Also emit top-level: video_id, video_duration, overall_goal, environment.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Frame extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_frames(video_path: str, num_frames: int = NUM_FRAMES_PER_CLIP) -> list:
    decoder = decoders.VideoDecoder(video_path)
    total_frames = decoder.metadata.num_frames
    indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
    frames_b64 = []
    for idx in indices:
        frame = decoder.get_frame_at(index=idx).data
        if frame.ndim == 3 and frame.shape[0] in (1, 3):
            frame = frame.permute(1, 2, 0)
        img = Image.fromarray(frame.cpu().numpy())
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        frames_b64.append(base64.b64encode(buf.getvalue()).decode())
    return frames_b64


def build_content_vllm(video_path: str, clip_id: str, frames_b64: list) -> list:
    return [
        {"type": "text", "text": f"Analyze this screen recording (clip id: {clip_id})."},
        *[
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f}"}}
            for f in frames_b64
        ],
    ]


def build_content_gemini(video_path: str, clip_id: str) -> list:
    video_bytes = Path(video_path).read_bytes()
    video_b64 = base64.b64encode(video_bytes).decode()
    return [
        {"type": "text", "text": f"Analyze this screen recording (clip id: {clip_id})."},
        {"type": "file", "file": {"file_id": f"data:video/mp4;base64,{video_b64}", "format": "video/mp4"}},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def run_one(clip: dict, model: dict, use_structured: bool) -> dict:
    video_path = clip["local_path"]
    clip_id = f"clip_{clip['id']}"

    if model["family"] == "vertex_gemini":
        content = build_content_gemini(video_path, clip_id)
    else:
        frames = extract_frames(video_path)
        content = build_content_vllm(video_path, clip_id, frames)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]

    kwargs = {
        "model": model["litellm_model"],
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }
    if model.get("api_base"):
        kwargs["api_base"] = model["api_base"]
        kwargs["api_key"] = model.get("api_key", "EMPTY")
    if use_structured:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "video_analysis", "schema": VideoAnalysis.model_json_schema()},
        }

    try:
        resp = litellm.completion(**kwargs)
        output = resp.choices[0].message.content
        usage = resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else dict(resp.usage)
        error = None
    except Exception as e:
        output = None
        usage = None
        error = str(e)

    return {
        "clip_id": clip["id"],
        "clip_type": clip.get("task_type"),
        "model": model["name"],
        "use_structured": use_structured,
        "response": output,
        "usage": usage,
        "error": error,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "laptop", "runpod-31b-only"])
    ap.add_argument("--manifest", default="raw/datasets/psai-first-pass/manifest.json")
    ap.add_argument("--output", default="raw/model-outputs/first-pass/raw-responses.parquet")
    ap.add_argument("--structured", action="store_true", default=True,
                    help="Use structured output (default). Use --no-structured for free-form.")
    ap.add_argument("--no-structured", dest="structured", action="store_false")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    models = build_models(args.phase)

    results = []
    total = len(manifest["clips"]) * len(models)
    i = 0
    for clip in manifest["clips"]:
        for model in models:
            i += 1
            print(f"[{i:3d}/{total:3d}] {model['name']:20s} clip {clip['id']:2d} ...", end="", flush=True)
            result = run_one(clip, model, args.structured)
            status = "✓" if result["error"] is None else f"✗ {result['error'][:60]}"
            print(f"  {status}")
            results.append(result)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_parquet(out)
    print(f"\nSaved {len(results)} rows to {out}")


if __name__ == "__main__":
    main()
```

</details>

## Step 1: Serve the models (laptop phase)

Per runbook 04:

```bash
# Terminal 1 (tmux pane 1): Molmo 2-8B on port 8000
vllm serve allenai/Molmo2-8B \
  --port 8000 \
  --host 0.0.0.0 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.88 \
  --limit-mm-per-prompt '{"video": 0, "image": 32}' \
  --trust-remote-code \
  --structured-outputs-config.backend xgrammar
```

**Note**: `"image": 32` because we're pre-decoding frames and sending them as image_url blocks (see scripts/harness.py). Molmo 2's native video path was validated in the smoke test; if that worked cleanly, we could also use `"video": 1, "image": 0` and the native video path. Choose based on what the smoke test said worked.

Start Molmo 2, wait for ready, run Phase A harness:

```bash
# Terminal 2: harness runner
cd /var/home/Alberto-Codes/Projects/molmo-video-analyzer-kt
source .venv/bin/activate
python scripts/harness.py --phase laptop \
                          --output raw/model-outputs/first-pass/raw-responses-laptop.parquet
```

**When Molmo 2 is done** (~30 min wall clock for 20 clips), stop the Molmo 2 server and serve Gemma 4-26B A4B AWQ on port 8001. Re-run the harness pointing at the same output parquet — it'll append for the Gemma 4 variant.

Or, simpler, serve both models at once if you have VRAM headroom: Molmo 2-8B (16 GB) + Gemma 4-26B AWQ (15 GB) = 31 GB total, **won't fit on a 24 GB 4090**. So sequential is the only option on the laptop.

## Step 2: Phase B (RunPod, Gemma 4-31B only)

```bash
# On the RunPod pod, runbook 02 complete
cd /workspace/molmo-video-analyzer-kt  # or wherever the kt lives

# Start Gemma 4-31B server
vllm serve google/gemma-4-31B-it \
  --port 8002 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '{"video": 0, "image": 32}' \
  --trust-remote-code \
  --structured-outputs-config.backend xgrammar &

# Wait for "Application startup complete"

# Run the 31B variant
python scripts/harness.py --phase runpod-31b-only \
                          --output raw/model-outputs/first-pass/raw-responses-31b.parquet
```

## Step 3: Sync parquets back to laptop

The pod has no git remote for the kt, so pull the five parquets back to the laptop checkout for committing:

```bash
# On the LAPTOP:
scp -P <pod-ssh-port> -i ~/.ssh/<key> \
  "root@<pod-ip>:/workspace/molmo-video-analyzer-kt/raw/model-outputs/first-pass/*.parquet" \
  ~/Projects/molmo-video-analyzer-kt/raw/model-outputs/first-pass/
```

Gemini parquets can either be produced directly on the laptop (if running the Gemini harness there) or synced alongside the vLLM outputs.

## Step 4: Verify the parquets

```bash
python3 -c "
import pandas as pd
from pathlib import Path
for f in sorted(Path('raw/model-outputs/first-pass').glob('*-full.parquet')):
    df = pd.read_parquet(f)
    n_ok = int(df['error'].isna().sum())
    print(f'{f.name:40s} rows={len(df)} ok={n_ok} avg_lat={df[\"latency_s\"].mean():5.1f}s avg_comp={int(df[\"completion_tokens\"].mean()):5d}')
"
```

**Expected (first-pass actual)**:
```
gemini-2.5-flash-full.parquet            rows=48 ok=48 avg_lat= 10.6s avg_comp= 1557
gemini-2.5-pro-full.parquet              rows=48 ok=48 avg_lat= 25.9s avg_comp= 1027
gemma4-26b-a4b-full.parquet              rows=48 ok=48 avg_lat= 31.8s avg_comp=  818
gemma4-31b-full.parquet                  rows=48 ok=48 avg_lat= 27.7s avg_comp=  936
molmo2-8b-full.parquet                   rows=48 ok=48 avg_lat= 38.0s avg_comp= 1092
```

5 files × 48 rows = 240 total inference calls. On the first pass: 240/240 successful, zero errors.

## Checklist before moving to judge scoring

- [ ] 5 parquets in `raw/model-outputs/first-pass/` — one per model, named `*-full.parquet`
- [ ] Each parquet has 48 rows (one per chunk)
- [ ] All 5 model names present: `hosted_vllm/allenai/Molmo2-8B`, `hosted_vllm/google/gemma-4-26B-A4B-it`, `hosted_vllm/google/gemma-4-31B-it`, `vertex_ai/gemini-2.5-flash`, `vertex_ai/gemini-2.5-pro`
- [ ] Error count manageable (< 5% per model — re-run the failing rows with `--limit`, or just retry the full run if prefix caching will make it fast)
- [ ] Sample responses look plausible on spot-check

**All ticked?** → `07-judge-scoring.md`

## Troubleshooting

- **vLLM OOM on Gemma 4-31B even on H100**: drop `--gpu-memory-utilization` to 0.88, max-model-len to 4096. First-pass actual was 0.92 util and fit with ~3 GB headroom.
- **LiteLLM returns prompt_tokens=17 on a Gemini target**: the video content was silently dropped. Use `scripts/run_gemini_harness.py` (google-genai direct) instead — LiteLLM's Vertex AI adapter has this bug as of 2026-04-10.
- **Gemini 2.5 Flash text output truncates at ~45 tokens**: thinking is enabled and the reasoning tokens are eating the `max_output_tokens` budget. Pass `--thinking-budget 0` to the Gemini harness.
- **Gemini 2.5 Pro returns `400 INVALID_ARGUMENT: "The model does not support setting thinking_budget to 0"`**: Pro variants require thinking. Pass `--thinking-budget -1` (dynamic) instead.
- **vLLM 0.11 falls back to text-only mode on Molmo 2**: the registry has no `Molmo2ForConditionalGeneration` in 0.11. Upgrade to vLLM ≥ 0.19 (runbook 02 prerequisite).
- **429 RESOURCE_EXHAUSTED on Vertex AI**: add exponential backoff. The harness scripts as committed don't have retry logic — add it per-model if rate-limited. First-pass Gemini runs had no 429s at 1 concurrent request; the judge run needed retries at 8 concurrent.
- **Gemini 3.x preview returns 404**: it's not accessible on every GCP project. Fall back to 2.5 Pro / Flash and document as a methodology limitation.
- **LiteLLM `response_format` not passed to vertex_ai backend**: upgrade LiteLLM to ≥1.60 and verify with `litellm._version`
- **Molmo 2 responses truncated at max_tokens**: bump `--max-model-len` to 16384 and `MAX_TOKENS` to 4096
- **Phase A takes > 2 hours on laptop**: check nvidia-smi while running — if GPU util is low, the bottleneck is frame decoding or network, not compute

## Discoveries log

- (empty — first execution pending)
