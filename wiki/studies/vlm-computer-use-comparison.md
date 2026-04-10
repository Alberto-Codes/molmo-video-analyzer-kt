---
title: "VLM computer-use comparison study"
type: study
status: methodology-draft
tags: [study, molmo2, gemma-4, gemini, computer-use, vlm, comparison]
created: 2026-04-10
updated: 2026-04-10
sources: [molmo2-paper, gemma4-hf-cards, gemini-video-api-docs, computer-use-datasets-research, litellm-adk-integration]
---

# VLM computer-use comparison study

**Research question**: How do Molmo 2, Gemma 4, and recent Gemini models compare on computer-use video understanding, using open-source datasets?

**Status**: **Methodology draft.** Primitives ingested, dataset chosen, tech stack decided. Ready to write the pre-flight runbook and run the first pass.

## The short version

- **Models**: Molmo 2-8B (via vLLM), Gemma 4-26B A4B MoE (via vLLM or HF transformers), Gemma 4-31B dense (H100 only, via HF transformers), Gemini 2.5 Flash + Gemini 3.1 Pro (via Vertex AI)
- **Dataset**: 20 clips from `anaisleila/computer-use-data-psai` (10 browser + 10 desktop, Easy/Medium difficulty, < 60s each)
- **Eval axis**: open-ended task description quality, scored via LLM-as-judge (Gemini 2.5 Pro as judge, with reference to the dataset's recorded reasoning steps)
- **Transport**: LiteLLM for all four models through a unified `completion()` call surface
- **Hardware**: RTX 4090 for 4-8B models, H100 via RunPod for 26-31B models, Vertex AI API for Gemini
- **Budget**: ~$3 for Gemini API calls + ~$5-10 for RunPod H100 time = **< $15 total**
- **Wall time estimate**: 2-4 hours including pod setup and judge scoring

## Why this study matters

Computer-use agents need VLMs that can describe what they're seeing on a screen. Three viable model families exist:

1. **Molmo 2 (Ai2, open)** — claims in its blog to **"beat Gemini 3 Pro on video tracking by a wide margin"**. If true, this is the default open choice for computer-use perception pipelines.
2. **Gemma 4 (Google, open)** — strong benchmarks on OCR and document understanding. Vision encoder varies by variant size (150M in E-series, 550M in 26B/31B).
3. **Gemini (Google, closed)** — the frontier baseline. API-only, but documented video-native handling and the lowest per-frame token cost on Gemini 3.

**What's actually known**:
- Molmo 2's tracking claim was tested on **natural-scene referring object segmentation** (MeViS, Ref-YT-VOS, Ref-DAVIS, ReasonVOS, Molmo2-Track). **Zero computer-use / GUI / screen-recording benchmarks** in its evaluation.
- Gemma 4 has **no published video benchmarks** on any variant's HF card — Google positioned it as "text + image with video as a bonus".
- Gemini publishes benchmark aggregates (Video-MMMU, VideoMME) but **no computer-use-specific scores**.

**What's unknown** (and what this study measures):
- Does Molmo 2's tracking strength on natural video generalize to computer-use / screen recordings?
- How does Gemma 4's frame-sequence approach compare to Molmo 2's video-native training on UI-heavy content?
- Is Gemini's closed frontier meaningfully better than the best open option, and by how much?
- What fails? Small text? Cursor tracking? Menu state? Temporal reasoning about sequences of clicks?
- Is the quality gap worth the cost/latency asymmetry?

## Critical methodological caveats (up front)

### Caveat 1: The Gemini 3 Pro claim is non-reproducible

The Molmo 2 paper (arXiv:2601.10611) tested against **Gemini 3 Pro**, which was discontinued on Vertex AI on **2026-03-26**. The current preview is **Gemini 3.1 Pro** — a distinct, sequential model released 2026-02-19. These are NOT aliases.

**Implication**: we cannot reproduce Molmo 2's claim verbatim. The study pivots to: *"How does Molmo 2 compare to the CURRENT Gemini frontier on computer-use video specifically?"* Gemini 3.1 Pro is stronger on reasoning (ARC-AGI-2 77.1% vs Gemini 3 Pro's ~38%) but has no published evidence of being stronger on video. We test both 2.5 Pro (GA, stable) and 3.1 Pro (preview, current frontier).

### Caveat 2: Molmo 2 has NEVER been trained on computer-use video

The Molmo 2 paper is explicit: all training video is **natural-scene**. Molmo2-VideoPoint (650k instances from 280k natural videos) and Molmo2-VideoTrack (15k queries from 3.6k natural clips) are both YouTube/stock-footage corpora. Zero UI, zero screen recordings, zero software workflows.

**Implication**: the paper's claim "Molmo 2 is great at video tracking" is about natural scenes. Its performance on computer-use is **domain transfer**, not a tested capability. The study measures how well that transfer works.

### Caveat 3: Vision encoder resolution limits

- Molmo 2: SigLIP 2 So400m/14 at **384×384**, **single crop per video frame** (no tiling). A 1920×1080 screen downscales ~5× linearly / ~25× in pixel count. **Small UI text will be unreadable.**
- Gemma 4 (26B/31B): ~550M vision encoder, but the **video token budget caps at 70 "soft tokens" per frame** — also implying heavy downscaling
- Gemini 3 family: 70 tokens/frame default, 280 at `MEDIA_RESOLUTION_HIGH`. Can opt into higher fidelity per frame at the cost of fewer frames

**Implication**: all three model families will struggle with small UI text. The comparison is about **relative performance** on degraded input, not absolute legibility. Some computer-use tasks may be fundamentally beyond current VLMs at these resolutions. The study documents which tasks are out of reach.

### Caveat 4: Default frame rates differ

- **Molmo 2**: default 2 FPS (per paper)
- **Gemma 4**: default 1 FPS, hard cap 32 frames / 60 seconds
- **Gemini**: default 1 FPS, customizable via `videoMetadata.fps`

**Implication**: running each model at its default gives Molmo 2 twice the temporal resolution. **The study pins all models at 1 FPS** for fairness, even though this forces Molmo 2 below its training default. Acknowledged as a limitation; a follow-up could re-test Molmo 2 at its 2 FPS default to quantify the delta.

### Caveat 5: Decoder backend asymmetry

- **Gemini (Vertex)**: Google decodes server-side from `gs://` URI. We don't control the decoder.
- **vLLM open models**: we pre-decode client-side with torchcodec (superior to cv2 for VFR content).

These decoders may produce slightly different frame content on VFR computer-use video. **Cannot be eliminated** — Google doesn't expose a "here are the frames I actually used" response field. **Documented, not fixed.**

## Methodology

### Dataset

**Primary**: 20 clips from `anaisleila/computer-use-data-psai` (see [entity page](../entities/computeruse-data-psai.md)).

**Selection procedure**:

1. Stream dataset metadata via `load_dataset(streaming=True)`
2. Dedupe (100 duplicates known to exist)
3. Filter: Difficulty ∈ {Easy, Medium}
4. Filter: DOM snapshots available (stronger ground truth)
5. Sample 10 browser tasks + 10 desktop tasks (natural 70/30 skew, manually balance for small sample)
6. `ffprobe` each for duration; reject anything > 120s, segment anything 60-120s into ≤60s windows
7. Freeze the final manifest as `raw/datasets/psai-first-pass/manifest.json`

**N=20 rationale**: enough to see patterns, small enough to hand-inspect all outputs, within Gemma 4's 32-frame / 60s cap.

### Models

| Model | Hardware | Serving path | LiteLLM prefix | Transformers version |
|---|---|---|---|---|
| **Molmo 2-8B** | RTX 4090 or H100 | vLLM | `hosted_vllm/allenai/Molmo2-8B` | vLLM-compatible |
| **Gemma 4-26B A4B MoE** | RTX 4090 (4-bit) or H100 | vLLM or HF | `hosted_vllm/google/gemma-4-26B-A4B-it` | ≥5.5 |
| **Gemma 4-31B dense** | **H100 only** | HF transformers | `hosted_vllm/google/gemma-4-31B-it` | ≥5.5 |
| **Gemini 2.5 Flash** | Vertex AI | API | `vertex_ai/gemini-2.5-flash` | N/A |
| **Gemini 3.1 Pro** | Vertex AI | API (preview) | `vertex_ai/gemini-3-1-pro` | N/A |

**Why these specific variants**:
- **Molmo 2-8B** because it's the canonical flagship. Skip 4B for first pass (nearly identical benchmark scores, adds run time).
- **Gemma 4-26B A4B** + **Gemma 4-31B dense** — cover the open Google frontier. Skip E2B/E4B because their smaller 150M vision encoder is a confound we don't want in the first pass.
- **Gemini 2.5 Flash** as the GA baseline (stable, cheap, well-documented).
- **Gemini 3.1 Pro** as the current frontier (preview, closest to what Molmo 2 claimed to beat in its now-retired "Gemini 3 Pro" column).
- **Skip Gemini 2.5 Pro** for the first pass — similar quality level to 2.5 Flash at ~4× cost; the real interesting comparison is Flash (cheap GA) vs 3.1 Pro (expensive preview).

### Prompt (identical across all models)

```
You are analyzing a screen recording of a user interacting with a computer.
Describe what the user does in this video. Be specific about:

1. What application or website they're using
2. The sequence of actions they perform (click, type, scroll, etc.)
3. What they appear to be trying to accomplish (their goal)
4. Any notable UI elements they interact with (buttons, forms, menus)

Keep the description concise: 4-8 sentences.
```

**Normalization notes**:
- `enable_thinking=false` passed to Molmo 2 (its Qwen3 backbone will otherwise burn output tokens on internal thinking tags)
- `media_resolution=UNSPECIFIED` for Gemini 3.1 (default 70 tokens/frame)
- No system prompt — keep it zero-shot and simple
- Temperature 0 if each provider supports it; otherwise default sampling with no explicit override

### Frame sampling (pinned)

- **All models**: 1 FPS, up to 32 frames per clip (matches Gemma 4's hard cap)
- For clips > 32 seconds: uniform sampling across duration (still 32 frames)
- **Pre-decoded with torchcodec** for vLLM-served models; sent as `image_url` base64 list
- **Native upload** to Gemini via `gs://` URI (Google decodes server-side)

### Evaluation: LLM-as-judge

**Judge model**: Gemini 2.5 Pro (not one of the models being evaluated — avoids self-preference).

**Judge prompt**:

```
You are evaluating how accurately a vision-language model described a screen
recording. You will see the reference reasoning steps (ground truth from the
dataset) and the model's description.

Reference reasoning steps:
{reference_reasoning_steps}

Model's description:
{model_response}

Score the model's description from 1-5 on each axis:

1. Action accuracy: Does the description correctly identify the user's
   actions (clicks, types, scrolls) and their order?
2. Goal understanding: Does the description correctly infer what the user
   is trying to accomplish overall?
3. UI element recognition: Does the description correctly identify specific
   UI elements (app names, button labels, form fields)?
4. Temporal grounding: Does the description correctly sequence events in time?
5. Hallucination: Does the description avoid claims not supported by the
   reference? (5 = no hallucinations; 1 = major hallucinations)

Return a JSON object with integer scores 1-5 for each axis and a brief
(1-2 sentence) justification for each score.
```

**Scoring aggregate**: mean of the five axes per (clip, model) pair. Per-axis scores retained for failure-mode analysis.

**Judge reliability check**: re-score 10% of the outputs twice (with temperature > 0) and measure Spearman correlation. If < 0.8, investigate judge instability before trusting the aggregate.

### Harness

Direct pandas + LiteLLM loop, as justified in the [Google ADK entity page](../entities/google-adk.md):

```python
import litellm
import pandas as pd
from pathlib import Path

MODELS = [
    {
        "name": "molmo2-8b",
        "family": "molmo2_vllm",
        "model": "hosted_vllm/allenai/Molmo2-8B",
        "api_base": "http://localhost:8000/v1",
        "api_key": "EMPTY",
    },
    {
        "name": "gemma4-26b-a4b",
        "family": "gemma4_vllm",
        "model": "hosted_vllm/google/gemma-4-26B-A4B-it",
        "api_base": "http://localhost:8001/v1",
        "api_key": "EMPTY",
    },
    {
        "name": "gemma4-31b",
        "family": "gemma4_hf",
        "model": "hosted_vllm/google/gemma-4-31B-it",
        "api_base": "http://localhost:8002/v1",
        "api_key": "EMPTY",
    },
    {
        "name": "gemini-2.5-flash",
        "family": "gemini_vertex",
        "model": "vertex_ai/gemini-2.5-flash",
    },
    {
        "name": "gemini-3.1-pro",
        "family": "gemini_vertex",
        "model": "vertex_ai/gemini-3-1-pro",
    },
]

PROMPT_TEMPLATE = Path("prompts/video_description.md").read_text()

manifest = pd.read_json("raw/datasets/psai-first-pass/manifest.json")

results = []
for _, clip in manifest.iterrows():
    for model_cfg in MODELS:
        content = build_video_content(model_cfg["family"], clip["video_path"], PROMPT_TEMPLATE)
        try:
            resp = litellm.completion(
                model=model_cfg["model"],
                messages=[{"role": "user", "content": content}],
                api_base=model_cfg.get("api_base"),
                api_key=model_cfg.get("api_key"),
                temperature=0,
            )
            description = resp.choices[0].message.content
            usage = resp.usage
        except Exception as e:
            description = f"[ERROR: {e}]"
            usage = None

        results.append({
            "clip_id": clip["id"],
            "difficulty": clip["difficulty"],
            "task_type": clip["type"],  # browser / desktop
            "model": model_cfg["name"],
            "description": description,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
        })

df = pd.DataFrame(results)
df.to_parquet("raw/model-outputs/first-pass/raw-responses.parquet")

# Judge scoring
judge_results = []
for row in df.itertuples():
    clip = manifest[manifest["id"] == row.clip_id].iloc[0]
    judge_prompt = build_judge_prompt(clip["reasoning_steps"], row.description)
    judge_resp = litellm.completion(
        model="vertex_ai/gemini-2.5-pro",
        messages=[{"role": "user", "content": judge_prompt}],
        response_format={"type": "json_object"},
    )
    scores = json.loads(judge_resp.choices[0].message.content)
    judge_results.append({
        "clip_id": row.clip_id,
        "model": row.model,
        **scores,
    })

judge_df = pd.DataFrame(judge_results)
judge_df.to_parquet("raw/model-outputs/first-pass/judge-scores.parquet")

# Comparison table
comparison = (
    judge_df.assign(mean_score=lambda d: d[AXES].mean(axis=1))
    .pivot_table(values="mean_score", index="clip_id", columns="model")
)
comparison.to_csv("raw/model-outputs/first-pass/comparison.csv")
```

**Target: ~100 lines total** (this sketch + the `build_video_content` helper + the `build_judge_prompt` helper).

## Expected timeline

- **Pre-flight** (dataset sample, model serving, env setup): ~1 hour
- **Inference loop** (20 clips × 5 models = 100 calls): ~30-45 min
- **Judge scoring** (100 responses × 1 judge call each): ~10-15 min
- **Analysis + writeup**: ~1 hour

**Total: 3-4 hours on a single RunPod session.**

## Budget

| Line item | Estimate |
|---|---|
| Gemini 2.5 Flash (30 clips × 17k tokens + judge) | ~$0.30 |
| Gemini 3.1 Pro (30 clips × 6k tokens) | ~$1.10 |
| Gemini 2.5 Pro (judge, 100 calls) | ~$0.50 |
| RunPod H100 (3-4 hours) | ~$8-12 |
| **Total** | **~$10-14** |

Budget is not a binding constraint.

## Deliverables

1. **`raw/datasets/psai-first-pass/manifest.json`** — the 20-clip manifest with IDs, difficulty, type, video paths, reasoning steps
2. **`raw/model-outputs/first-pass/raw-responses.parquet`** — 100 rows of model outputs with token counts
3. **`raw/model-outputs/first-pass/judge-scores.parquet`** — 100 rows of 5-axis judge scores
4. **`raw/model-outputs/first-pass/comparison.csv`** — pivot table, clips × models, mean scores
5. **This study page** — updated Results and Findings sections
6. **Per-model failure mode notes** — what each model consistently gets wrong, added to the model entity pages

## Results

_Pending — not yet run._

## Findings

_Pending — filled in after the first pass._

## Next steps (after first pass)

1. **Expand to AgentNet** (OpenCUA) if the first pass validates methodology — gives us pyautogui ground truth and programmatic action verification
2. **Try higher `media_resolution`** on Gemini 3.1 Pro (`HIGH` = 280 tokens/frame vs default 70) to see if the extra fidelity helps with small UI text
3. **Re-test Molmo 2 at its default 2 FPS** (up from the pinned 1 FPS) to quantify the temporal-resolution delta
4. **Add Gemma 4 E4B** as a mobile-class data point (different 150M vision encoder)
5. **Add Gemini 2.5 Pro** for the "stable production frontier" data point we skipped
6. **Switch to structured extraction** (JSON schema output) rather than free-form description, for better automated scoring
7. **Companion still-image study** on UI-Vision to isolate vision-tower quality from temporal reasoning

## Connections

- [Molmo 2 entity](../entities/molmo-2.md) — the native video contender
- [Gemma 4 entity](../entities/gemma-4.md) — the Google open competitor
- [Gemini entity](../entities/gemini.md) — the closed frontier baseline
- [computeruse-data-psai entity](../entities/computeruse-data-psai.md) — the dataset
- [LiteLLM entity](../entities/litellm.md) — the transport layer
- [Google ADK entity](../entities/google-adk.md) — why we're NOT using ADK eval
- [Video tokenization concept](../concepts/video-tokenization.md) — why we pin at 1 FPS
- [HF vs vLLM for video concept](../concepts/hf-vs-vllm-for-video.md) — decoder strategy
- [Computer-use datasets landscape concept](../concepts/computer-use-datasets-landscape.md) — why psai won
- [Molmo 2 paper source](../sources/molmo2-paper.md) — the Gemini 3 Pro comparison context

## Pending runbook dependencies

Before the first pass can run, these runbook pages need to exist:

- [ ] `runbooks/direnv-gcp-setup.md` — direnv + `gcloud auth application-default login` + VERTEXAI env vars
- [ ] `runbooks/dataset-sampling.md` — the 8-step psai selection procedure
- [ ] `runbooks/vllm-serving-molmo2-gemma4.md` — vLLM server commands for the open models
- [ ] `runbooks/harness-execution.md` — how to actually run the pandas + LiteLLM loop above
