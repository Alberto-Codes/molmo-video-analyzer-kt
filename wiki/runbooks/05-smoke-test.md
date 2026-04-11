---
title: "Smoke test: 2×2×3 matrix, go/no-go decision"
type: runbook
tags: [runbook, smoke-test, structured-output, schema-ordering, format-tax, descoped]
created: 2026-04-10
updated: 2026-04-10
execution_log: [2026-04-10 descoped]
sources: [structured-output-quality-literature]
---

> **⚠️ DESCOPED 2026-04-10.** This runbook was not executed as designed. The 2×2×3 matrix was replaced with a 3-call manual spot check:
> 1. Free-form prompt sent to Molmo 2-8B via vLLM 0.19 → rich detailed description (correctly named OBS Studio + MS Word, quoted "The Future of Technology", "Calibri", "Key Focus Areas").
> 2. Same prompt + schema via xgrammar `response_format` → much shorter output, **misidentified the app as "Open Interpreter"** (not in the video) and produced invalid timestamps (`">23"` instead of `"00:23"`). Format tax observed directly.
> 3. LiteLLM `video_url` passthrough to `hosted_vllm/` → clean pass-through, 3.41s, correct content.
>
> **Decision**: skip the full matrix, run the main harness free-form to match the sibling `molmo-video-analyzer` project's production choice. Format-tax studies on VLMs remain an open research opportunity — the first-pass main harness at least produces the first public data point confirming the effect exists on Molmo 2.
>
> **Also discovered on this test**: LiteLLM's `vertex_ai/gemini-*` adapter silently drops `video_url` content — `prompt_tokens: 17` with no video processed. Gemini targets must use `google-genai` direct, not LiteLLM. Documented in the main [study page](../studies/vlm-computer-use-comparison.md#configuration-delta-from-the-methodology) and in [litellm entity](../entities/litellm.md).
>
> The rest of this runbook is retained as a reference design for future format-tax work but should not be executed as-is.

# Smoke test — 2×2×3 matrix

**Purpose**: before committing to the full 100-call study, run a pre-flight that measures the three biggest unknowns:

1. **Does vLLM structured output work with multimodal input?** Undocumented for Molmo 2 and Gemma 4. Highest technical risk.
2. **What's the format-tax delta** between free-form and schema-constrained output on each model? Literature predicts near-zero for Gemini, 5-15pp for open VLMs.
3. **Does reasoning-first field ordering matter** as the literature says it should? If yes, we use the reasoning-first variant of the schema; if no, the ordering isn't load-bearing.

**Design**: 5 clips × 3 models × 2 output formats × 2 schema orderings = **60 inference calls + 60 judge calls = 120 total calls**.

**Time**: ~30-45 min wall clock.

**Cost**:
- Laptop: ~free (only Gemini API calls cost money, ~$0.10)
- RunPod: ~$1-2 (30 min of H100 time + ~$0.10 API)

**Runs on**: laptop or RunPod (per runbook 02a or 02). The pre-run setup is identical.

## What the go/no-go decision answers

After the smoke test, you'll have enough data to answer:

| Question | Criterion |
|---|---|
| Does vLLM + multimodal + schema work on Molmo 2? | Schema compliance ≥ 95% on 5 clips |
| Does vLLM + multimodal + schema work on Gemma 4? | Same |
| Does Gemini accept video + `response_json_schema`? | Same |
| Is format tax < 5pp on reasoning axes? | Judge score delta free-form vs structured |
| Does reasoning-first beat answer-first by > 3pp? | Judge score delta between schema orderings |

**Decision rules**:

- **All four compliance checks pass + format tax ≤ 5pp** → proceed with structured output reasoning-first schema (the default plan)
- **Compliance < 95% on any model** → investigate why before proceeding. Possible fixes: switch vLLM backend (outlines instead of xgrammar), simplify schema, fall back to free-form
- **Format tax > 5pp on reasoning axes** → reconsider structured output adoption. Options: use free-form with deterministic regex parsing, or accept the tax and document it
- **Ordering delta < 3pp** → reasoning-first still chosen by default, but flag that the literature's "biggest single mitigation" doesn't hold in our setup

## Prerequisites

- Runbook 01 (direnv + GCP) done
- Runbook 02 (RunPod) OR 02a (laptop dev) done
- Runbook 03 (dataset sampling) done — `manifest.json` exists with 20 clips
- Runbook 04 (vLLM serving) done — at minimum Molmo 2 and Gemma 4-26B A4B are running
- `scripts/schema.py` present (it should be; included in the kt at commit 6f60fed forward)

## Step 1: Pick the 5 smoke test clips

```bash
cd /var/home/Alberto-Codes/Projects/molmo-video-analyzer-kt
source .venv/bin/activate  # or /workspace/.venv-mvakt/bin/activate on RunPod

python <<'PYEOF'
import json
import random
from pathlib import Path

manifest = json.loads(Path("raw/datasets/psai-first-pass/manifest.json").read_text())
random.seed(42)

# Pick 5 clips — 3 browser + 2 desktop for balance
browser = [c for c in manifest["clips"] if c["task_type"] in ("browser", "Browser", "web")][:15]
desktop = [c for c in manifest["clips"] if c["task_type"] in ("desktop", "Desktop", "app")][:15]

random.shuffle(browser)
random.shuffle(desktop)

smoke_clips = browser[:3] + desktop[:2]

smoke_manifest = {
    "parent_manifest": "raw/datasets/psai-first-pass/manifest.json",
    "random_seed": 42,
    "sample_size": 5,
    "clips": smoke_clips,
}

Path("raw/datasets/psai-smoke-test").mkdir(parents=True, exist_ok=True)
Path("raw/datasets/psai-smoke-test/manifest.json").write_text(
    json.dumps(smoke_manifest, indent=2, default=str)
)

for c in smoke_clips:
    print(f"  [{c['id']}] {c['task_type']:8s}  {c.get('duration_sec', '?')}s  {Path(c['local_path']).name if c.get('local_path') else 'NO LOCAL PATH'}")

print(f"\nSmoke manifest written to raw/datasets/psai-smoke-test/manifest.json")
PYEOF
```

**Expected**: 5 clips listed, all with `local_path` pointing at cached MP4 files.

## Step 2: Generate the four variants per clip

The script runs each of the 5 clips through 4 variants per model:
- Free-form + reasoning-first prompt
- Free-form + answer-first prompt
- Structured + reasoning-first schema (VideoAnalysis)
- Structured + answer-first schema (VideoAnalysisAnswerFirst)

5 clips × 3 models × 4 variants = 60 inference calls.

Create `scripts/smoke_test.py`:

```python
#!/usr/bin/env python
"""Smoke test runner for the VLM computer-use comparison study."""
import base64
import json
import sys
from pathlib import Path

import litellm
import pandas as pd
import torchcodec.decoders as decoders

sys.path.insert(0, str(Path(__file__).parent))
from schema import VideoAnalysis, VideoAnalysisAnswerFirst, parse_freeform_to_video_analysis

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

# Adjust api_base per environment (laptop vs RunPod)
LOCAL_VLLM_BASE = "http://localhost:8000/v1"
GEMMA_VLLM_BASE = "http://localhost:8001/v1"

MODELS = [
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
        "litellm_model": "hosted_vllm/google/gemma-4-26B-A4B-it",  # or cyankiwi awq
        "api_base": GEMMA_VLLM_BASE,
        "api_key": "EMPTY",
    },
    {
        "name": "gemini-2.5-flash",
        "family": "vertex_gemini",
        "litellm_model": "vertex_ai/gemini-2.5-flash",
        "api_base": None,
        "api_key": None,
    },
]

NUM_FRAMES = 16  # smoke test uses fewer frames than the full run
OUTPUT_FORMATS = ["freeform", "structured"]
SCHEMA_ORDERINGS = ["reasoning_first", "answer_first"]


# ─────────────────────────────────────────────────────────────────────────────
# Frame extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_frames(video_path: str, num_frames: int = NUM_FRAMES) -> list:
    """Extract N frames uniformly from video via torchcodec. Returns list of base64-encoded JPEGs."""
    from PIL import Image
    import io

    decoder = decoders.VideoDecoder(video_path)
    total_frames = decoder.metadata.num_frames
    indices = [int(i * total_frames / num_frames) for i in range(num_frames)]

    frames_b64 = []
    for idx in indices:
        frame = decoder.get_frame_at(index=idx).data  # tensor HxWxC or CxHxW
        if frame.ndim == 3 and frame.shape[0] in (1, 3):
            frame = frame.permute(1, 2, 0)
        img = Image.fromarray(frame.cpu().numpy())
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        frames_b64.append(base64.b64encode(buf.getvalue()).decode())
    return frames_b64


# ─────────────────────────────────────────────────────────────────────────────
# Prompt construction
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT_REASONING_FIRST = """You are analyzing a screen recording of a user interacting with a computer. Produce a structured description of each distinct user action.

For each step, emit (in this order):
- id: 1-indexed sequential
- start / end: MM:SS timestamps
- description: one sentence explaining what happened
- intent: why the user did this
- observed_state: what the UI looked like before (precondition)
- expected_outcome: what should happen after (postcondition)
- action: {type, target, value}

Action type must be one of: click, double_click, right_click, type, key, scroll, drag, hover, navigate, launch_app, wait, read, verify, other.

Also emit top-level: video_id, video_duration, overall_goal, environment.
"""

SYSTEM_PROMPT_ANSWER_FIRST = """You are analyzing a screen recording of a user interacting with a computer. Produce a structured description of each distinct user action.

For each step, emit (in this order):
- id: 1-indexed sequential
- start / end: MM:SS timestamps
- action: {type, target, value}
- description: one sentence explaining what happened
- intent: why the user did this
- observed_state: what the UI looked like before
- expected_outcome: what should happen after

Action type must be one of: click, double_click, right_click, type, key, scroll, drag, hover, navigate, launch_app, wait, read, verify, other.

Also emit top-level: video_id, video_duration, overall_goal, environment.
"""


def build_content(video_path: str, clip_id: str, frames_b64: list) -> list:
    content = [
        {"type": "text", "text": f"Analyze this screen recording (clip id: {clip_id}). Emit the structured description."},
    ]
    for f in frames_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f}"}})
    return content


def build_content_gemini_video(video_path: str, clip_id: str) -> list:
    """Gemini accepts the video file directly as bytes — more efficient than pre-decoded frames."""
    video_bytes = Path(video_path).read_bytes()
    video_b64 = base64.b64encode(video_bytes).decode()
    return [
        {"type": "text", "text": f"Analyze this screen recording (clip id: {clip_id}). Emit the structured description."},
        {"type": "file", "file": {"file_id": f"data:video/mp4;base64,{video_b64}", "format": "video/mp4"}},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

def run_variant(clip: dict, model: dict, output_format: str, schema_ordering: str) -> dict:
    """Run one (clip, model, format, ordering) variant and return the result dict."""
    video_path = clip["local_path"]
    clip_id = f"clip_{clip['id']}"

    # System prompt
    system = SYSTEM_PROMPT_REASONING_FIRST if schema_ordering == "reasoning_first" else SYSTEM_PROMPT_ANSWER_FIRST

    # Content: pre-decoded frames for vLLM models, native video for Gemini
    if model["family"] == "vertex_gemini":
        content = build_content_gemini_video(video_path, clip_id)
    else:
        frames = extract_frames(video_path, num_frames=NUM_FRAMES)
        content = build_content(video_path, clip_id, frames)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]

    # Response format
    if output_format == "structured":
        if schema_ordering == "reasoning_first":
            response_format = {"type": "json_schema", "json_schema": {"name": "video_analysis", "schema": VideoAnalysis.model_json_schema()}}
        else:
            response_format = {"type": "json_schema", "json_schema": {"name": "video_analysis_af", "schema": VideoAnalysisAnswerFirst.model_json_schema()}}
    else:
        response_format = None

    kwargs = {
        "model": model["litellm_model"],
        "messages": messages,
        "temperature": 0,
        "max_tokens": 2048,
    }
    if model["api_base"]:
        kwargs["api_base"] = model["api_base"]
        kwargs["api_key"] = model["api_key"]
    if response_format:
        kwargs["response_format"] = response_format

    try:
        resp = litellm.completion(**kwargs)
        output = resp.choices[0].message.content
        error = None
    except Exception as e:
        output = None
        error = str(e)

    # Validate schema compliance (structured only)
    schema_valid = None
    if output_format == "structured" and output:
        try:
            cls = VideoAnalysis if schema_ordering == "reasoning_first" else VideoAnalysisAnswerFirst
            cls.model_validate_json(output)
            schema_valid = True
        except Exception:
            schema_valid = False

    return {
        "clip_id": clip["id"],
        "clip_type": clip.get("task_type"),
        "model": model["name"],
        "output_format": output_format,
        "schema_ordering": schema_ordering,
        "response": output,
        "schema_valid": schema_valid,
        "error": error,
    }


def main():
    manifest = json.loads(Path("raw/datasets/psai-smoke-test/manifest.json").read_text())
    results = []

    for clip in manifest["clips"]:
        for model in MODELS:
            for output_format in OUTPUT_FORMATS:
                for schema_ordering in SCHEMA_ORDERINGS:
                    print(f"[{clip['id']:2d}] {model['name']:20s} {output_format:10s} {schema_ordering:17s} ...", end="", flush=True)
                    result = run_variant(clip, model, output_format, schema_ordering)
                    status = "✓" if result["error"] is None else "✗ " + result["error"][:50]
                    print(f"  {status}")
                    results.append(result)

    out_dir = Path("raw/model-outputs/smoke-test")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_parquet(out_dir / "raw-responses.parquet")

    # Schema compliance summary
    print("\n=== Schema compliance (structured only) ===")
    compliance = df[df["output_format"] == "structured"].groupby(["model", "schema_ordering"])["schema_valid"].mean()
    print(compliance)

    print("\n=== Errors ===")
    errors = df[df["error"].notna()][["clip_id", "model", "output_format", "schema_ordering", "error"]]
    if len(errors) == 0:
        print("(none)")
    else:
        print(errors.to_string())


if __name__ == "__main__":
    main()
```

Save as `scripts/smoke_test.py`, then run:

```bash
python scripts/smoke_test.py
```

**Expected runtime**: 20-30 min (60 calls, ~20-30s each for Molmo 2 / Gemma 4, ~10-15s for Gemini).

**Expected output**:

```
 [1] molmo2-8b            freeform   reasoning_first   ✓
 [1] molmo2-8b            freeform   answer_first      ✓
 [1] molmo2-8b            structured reasoning_first   ✓
 [1] molmo2-8b            structured answer_first      ✓
 [1] gemma4-26b-a4b       freeform   reasoning_first   ✓
 ... (60 lines) ...

=== Schema compliance (structured only) ===
model              schema_ordering
gemini-2.5-flash   answer_first       1.0
                    reasoning_first    1.0
gemma4-26b-a4b      answer_first       ?
                    reasoning_first    ?
molmo2-8b           answer_first       ?
                    reasoning_first    ?
```

**The critical rows are the vLLM models.** If they show 1.0 compliance, structured output works on vLLM multimodal. If they show 0.0, it doesn't.

## Step 3: Judge the 60 smoke test outputs

Use Gemini 2.5 Pro as the judge per the [LLM-as-judge methodology](../concepts/llm-as-judge.md). The judge prompt scores each (clip, model, variant) combo on the 5-axis rubric.

**For brevity**, the judge scoring script is embedded inline in runbook 07 (`07-judge-scoring.md`). For the smoke test we run it with the smoke test manifest:

```bash
python scripts/judge_scoring.py --input raw/model-outputs/smoke-test/raw-responses.parquet \
                                 --output raw/model-outputs/smoke-test/judge-scores.parquet \
                                 --manifest raw/datasets/psai-smoke-test/manifest.json
```

See `07-judge-scoring.md` for the script.

## Step 4: Analyze the results

```python
import pandas as pd

judge_df = pd.read_parquet("raw/model-outputs/smoke-test/judge-scores.parquet")

# Format tax: free-form vs structured, per model, averaged across axes
format_delta = (
    judge_df.groupby(["model", "output_format", "schema_ordering"])
    .agg({"action_accuracy": "mean", "goal_understanding": "mean",
          "ui_recognition": "mean", "temporal_grounding": "mean",
          "hallucination": "mean"})
)
print(format_delta)

# Reasoning-first vs answer-first delta (reasoning axes)
reasoning_axes = ["goal_understanding", "intent"]  # etc
ordering_delta = (
    judge_df[judge_df["output_format"] == "structured"]
    .groupby(["model", "schema_ordering"])[reasoning_axes]
    .mean()
)
print(ordering_delta)
```

## Step 5: Go / no-go decision

**Based on compliance + delta measurements**:

| Metric | Threshold | What to do if failed |
|---|---|---|
| vLLM schema compliance | ≥ 95% | Investigate. Try alternative backend (`--structured-outputs-config.backend outlines`). If still fails, adopt free-form + deterministic parsing fallback. |
| Format tax on reasoning axes | ≤ 5 pp | Structured output is worth the trade. If > 5 pp, reconsider — maybe free-form + judge extraction is cleaner. |
| Reasoning-first vs answer-first delta | > 3 pp | Reasoning-first confirmed as the right schema. Use it in the full study. |
| Judge reliability (if measured) | Spearman ≥ 0.6 | See runbook 07 for the reliability check. |

**If all four pass** → proceed with structured output + reasoning-first schema for the full study (runbook 06).

**If any fail** → document the failure mode in this runbook's discoveries log, choose a fallback path (see the `structured-output-for-vlm-video.md` concept page for options), and re-run the smoke test with the fallback.

## Checklist before moving to the full harness run

- [ ] Smoke test manifest frozen (`raw/datasets/psai-smoke-test/manifest.json`)
- [ ] 60 inference calls completed (`raw/model-outputs/smoke-test/raw-responses.parquet`)
- [ ] Schema compliance ≥ 95% on all three models for structured variants
- [ ] Judge scoring completed (`raw/model-outputs/smoke-test/judge-scores.parquet`)
- [ ] Format tax ≤ 5 pp on reasoning axes
- [ ] Reasoning-first vs answer-first delta measured and documented
- [ ] Go/no-go decision recorded in the study page's Results section

**All ticked + go decision?** → `06-harness-execution.md`

**No-go or failed compliance?** → document in this runbook's discoveries log, pick a fallback, re-run.

## Troubleshooting

- **Molmo 2 schema compliance = 0%**: vLLM's multimodal + xgrammar combination doesn't work for Molmo 2. Try: (a) switch to `outlines` backend via `--structured-outputs-config.backend outlines` and re-run Step 2; (b) fall back to free-form with deterministic regex parsing (see `parse_freeform_to_video_analysis` in `scripts/schema.py`).
- **Gemma 4 schema compliance = 0%**: same as Molmo 2 troubleshooting.
- **Gemini 2.5 Flash returns "Structured output guarantees syntactically correct JSON, it does not guarantee semantic correctness" or 400 error**: schema has unsupported features. Check that `Action.value` uses flat per-type fields (not `Optional[object]`) — see `pydantic-schema-cross-engine-compatibility.md`.
- **LiteLLM `file` content block fails for Vertex AI**: maybe Gemini needs the base64 inline payload differently. Try `"type": "image_url"` with base64 data URI instead — but that'd give Gemini frames instead of native video, confounding the comparison.
- **60 calls but judge scoring shows NaN everywhere**: the judge couldn't parse the output. Inspect `raw-responses.parquet` to see what the models actually emitted.
- **`extract_frames` errors on torchcodec**: fall back to cv2: `cv2.VideoCapture` + `cap.read()` loop. Less robust but universal.

## Discoveries log

- (empty — first execution pending)
