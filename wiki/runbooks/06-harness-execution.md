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

## The harness script

Create `scripts/harness.py`:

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

## Step 3: Merge results

```bash
# On the laptop after pulling the 31b parquet back from RunPod
python <<'PYEOF'
import pandas as pd
laptop = pd.read_parquet("raw/model-outputs/first-pass/raw-responses-laptop.parquet")
runpod = pd.read_parquet("raw/model-outputs/first-pass/raw-responses-31b.parquet")
merged = pd.concat([laptop, runpod], ignore_index=True)
merged.to_parquet("raw/model-outputs/first-pass/raw-responses.parquet")
print(f"Merged: {len(merged)} rows from {merged['model'].unique()}")
PYEOF
```

**Expected**: 100 rows (20 clips × 5 models), all five model names present.

## Step 4: Verify the raw-responses parquet

```bash
python <<'PYEOF'
import pandas as pd
df = pd.read_parquet("raw/model-outputs/first-pass/raw-responses.parquet")

print(f"Total rows: {len(df)}")
print(f"Unique clips: {df['clip_id'].nunique()}")
print(f"Unique models: {df['model'].nunique()}")
print(f"Errors: {df['error'].notna().sum()}")

print("\nPer-model counts:")
print(df.groupby("model").size())

print("\nSample response from Molmo 2:")
molmo_row = df[df["model"] == "molmo2-8b"].iloc[0]
print(molmo_row["response"][:500] if molmo_row["response"] else "(no response)")
PYEOF
```

**Expected**: 100 rows, 5 unique models, 20 unique clips, 0 errors, sensible sample response.

## Checklist before moving to judge scoring

- [ ] `raw/model-outputs/first-pass/raw-responses.parquet` exists
- [ ] 100 rows (20 clips × 5 models)
- [ ] All 5 model variants present: molmo2-8b, gemma4-26b-a4b, gemma4-31b, gemini-2.5-flash, gemini-3.1-pro
- [ ] Error count manageable (< 5% — retry failed rows if more)
- [ ] Sample responses look plausible on spot-check

**All ticked?** → `07-judge-scoring.md`

## Troubleshooting

- **vLLM OOM on Gemma 4-31B even on H100**: drop `--gpu-memory-utilization` to 0.88, max-model-len to 4096
- **Gemini 2.5 Flash returns `INVALID_ARGUMENT: Video exceeds 20 MB`**: inline base64 is limited to 100 MB total request, but individual file block has stricter limits. Use `Part.from_uri(gs://...)` via a GCS bucket instead, or shrink clips
- **Gemini 3.1 Pro quota errors**: preview models have tighter quotas. Add retries with exponential backoff in `run_one`
- **LiteLLM `response_format` not passed to vertex_ai backend**: upgrade LiteLLM to ≥1.60 and verify with `litellm._version`
- **Molmo 2 responses truncated at max_tokens**: bump `--max-model-len` to 16384 and `MAX_TOKENS` to 4096
- **Phase A takes > 2 hours on laptop**: check nvidia-smi while running — if GPU util is low, the bottleneck is frame decoding or network, not compute

## Discoveries log

- (empty — first execution pending)
