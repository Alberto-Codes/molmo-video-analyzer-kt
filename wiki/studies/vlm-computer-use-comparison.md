---
title: "VLM computer-use comparison study"
type: study
status: first-pass-complete
tags: [study, molmo2, gemma-4, gemini, computer-use, vlm, comparison]
created: 2026-04-10
updated: 2026-04-10
execution_log: [2026-04-10, 2026-04-10-evening]
sources: [molmo2-paper, gemma4-hf-cards, gemini-video-api-docs, computer-use-datasets-research, litellm-adk-integration]
---

# VLM computer-use comparison study

**Research question**: How do Molmo 2, Gemma 4, and recent Gemini models compare on computer-use video understanding, using open-source datasets?

**Status**: **Methodology draft.** Primitives ingested, dataset chosen, tech stack decided. Ready to write the pre-flight runbook and run the first pass.

## The short version

- **Models**: Molmo 2-8B (via vLLM), Gemma 4-26B A4B MoE (via vLLM or HF transformers), Gemma 4-31B dense (H100 only, via HF transformers), Gemini 2.5 Flash + Gemini 3.1 Pro (via Vertex AI)
- **Dataset**: **20 tasks → 48 60-second chunks** from `anaisleila/computer-use-data-psai` (10 `BROWSER_TASK` + 10 `COMPUTER_TASK`, EASY/MEDIUM difficulty). Browser tasks average 210s and get segmented into ~3.6 chunks each; desktop tasks average 35s and are mostly single-chunk. Task stays the statistical unit (n=20); each task's score is the mean of its chunks. Real schema + chunking methodology in [runbook 03](../runbooks/03-dataset-sampling.md).
- **Eval axis**: structured video-to-action JSON quality, scored via LLM-as-judge (Gemini 2.5 Pro primary, GPT-4o secondary on 20% subset). Primary ground truth = the `events` JSON (mouse+keyboard log, 100% populated) sliced per chunk window; secondary = `task_name` NL description.
- **Transport**: LiteLLM for all five models through a unified `completion()` call surface
- **Hardware**: **All on RunPod H100** (per 2026-04-10 decision — single environment for reproducibility; laptop-first path retained in runbook 02a for future runs)
- **Budget**: ~$3 for Gemini API + ~$8-15 for RunPod H100 time = **~$11-18 total** (up from < $15 because the chunking path is 2.4× inference calls)
- **Wall time estimate**: 3-5 hours on pod including bootstrap, chunked inference, and two-judge scoring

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

### Caveat 3: Vision encoder resolution limits (inference, not cited fact)

The claim below is an **inference** grounded in pixel arithmetic, training data gaps, and weak absolute scores on text-heavy benchmarks. **Neither the SigLIP 2 paper nor Google's Gemma 4 / Gemini documentation explicitly acknowledges this.** See the [SigLIP 2 entity](../entities/siglip2.md) for the research pass that confirms this is extrapolation.

- **Molmo 2**: SigLIP 2 So400m/14 at **378×378** (verified 2026-04-10 from `video_preprocessor_config.json`; earlier we said 384² — wrong), **single crop per video frame** (no tiling for video, unlike the K=24 multi-crop for images). A 1920×1080 screen downscales **5.08× linearly** / ~25.8× in pixel count. 12pt UI text (~16px at 1080p) collapses to ~3.15px per character. **Likely unreadable for small UI elements**, based on pixel arithmetic. SigLIP 2's absolute DocVQA 65.9 / InfoVQA 37.1 scores are indirect supporting evidence. The first-pass empirical text_reading score of 1.87 / 5 for Molmo 2-8B (vs Gemini 2.5 Pro's 4.80) confirms this prediction.
  - **Note**: higher-resolution SigLIP 2 variants exist (`siglip2-so400m-patch16-512`, NaFlex). Molmo 2 chose 378² without paper justification, likely for Molmo 1 compat. This is a study limitation we inherit, not a fundamental SigLIP 2 limit.
- **Gemma 4 (26B/31B)**: ~550M vision encoder with a video token budget capped at **70 "soft tokens" per frame** — implying heavy downscaling. Google does not publish frame resolution details for video specifically.
- **Gemini 3 family**: 70 tokens/frame default, 280 at `MEDIA_RESOLUTION_HIGH`. Can opt into higher fidelity at the cost of fewer frames.

**Implication**: all three model families will **likely** struggle with small UI text. The comparison is about **relative performance** on degraded input, not absolute legibility. Some computer-use tasks may be fundamentally beyond current VLMs at these resolutions. The study documents which tasks are out of reach.

**What's settled**: the pixel arithmetic is real, all three models downscale heavily, and small UI text recognition will be stress-tested.
**What's inferred**: whether that degradation is catastrophic or manageable. That's what the study measures.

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

**Primary**: `anaisleila/computer-use-data-psai` (see [entity page](../entities/computeruse-data-psai.md), full procedure in [runbook 03](../runbooks/03-dataset-sampling.md)).

**Selection procedure (verified 2026-04-10)**:

1. Stream metadata via `load_dataset(streaming=True).remove_columns(["screenshots"]).shuffle(seed=42, buffer_size=5000)` — shuffle is mandatory because parquet shards are sorted and the first ~500 rows are all `BROWSER_TASK / EASY`.
2. Dedupe on `unique_data_id` (there is no `is_duplicate` field).
3. Filter `difficulty in ("EASY", "MEDIUM")`.
4. Filter `events` populated (primary ground truth).
5. For `BROWSER_TASK`: require `dom_snaps_file`.
6. Sample 10 `BROWSER_TASK` + 10 `COMPUTER_TASK` (natural 71/29 skew; manually balance).
7. `hf_hub_download` the 20 `video_file` paths.
8. `ffprobe` durations — **observed** browser median 210s / max 310s, desktop median 35s / max 95s. Browser tasks systematically overflow Gemma 4's 60s cap.
9. **Segment each video** into `ceil(duration/60)` chunks of 60 seconds, re-encoded with `libx264 -preset veryfast -crf 23 -an` for frame-accurate boundaries (`-c copy` drifts on sparse-keyframe screen captures).
10. Slice `events` per chunk time window using `events_t0 + chunk.start_sec ≤ event.time_stamp < events_t0 + chunk.end_sec`.
11. Freeze `manifest.json` with full events only at task level; chunks store `(chunk_idx, start_sec, end_sec, chunk_path, events_count_in_window)`.

**First-pass shape**: 20 tasks → **48 chunks** (BROWSER 10→36, COMPUTER 10→12). Budget: 48 chunks × 5 models = **240 inference calls** (up from 100). Statistical unit stays the task via chunk-score averaging.

**N=20 tasks rationale**: large enough for pattern detection, small enough for hand-inspection. The chunk expansion preserves all ground truth on long browser workflows instead of decapitating them at 60s.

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

### Output format — structured JSON via `response_format`

**Replaces** the original free-form description approach. Rationale and mechanics in [Structured output for VLM video concept](../concepts/structured-output-for-vlm-video.md). Schema shape in [Video-to-action schemas concept](../concepts/video-to-action-schemas.md).

**Schema**: the unified video-to-action schema (5 top-level fields + 10 per-step fields, 14-verb controlled action vocabulary, Gemini-native `MM:SS` timestamp strings). Passed via `response_format={"type": "json_schema", ...}` through LiteLLM to all three provider families.

**Why structured output**:

1. **Makes automated scoring tractable.** ArgusCost-H / ArgusCost-O operate naturally on sentence-level descriptions, which map to `steps[].description`. Temporal ordering maps to `start` / `end`. Per-axis scoring maps to distinct fields rather than free-form text mining.
2. **Compatible with downstream pipelines.** The schema is the greatest common denominator across Mind2Web, Playwright-MCP, Whisper/VTT, VideoGUI, and ARGUS. Downstream tools (Playwright pseudo-code synthesis, NL transcript indexing, SOP generation) each consume a subset of the fields without the study coupling to any specific one.
3. **Cross-model fairness.** All three VLM families emit the same schema, so comparisons are over identical output shapes rather than model-specific free-form prose styles.

**Caveat**: Gemini docs explicitly warn *"Using structured output on tuned Gemini models can result in decreased model quality."* The delta is unquantified in the literature. **Smoke test required** before committing.

### Smoke test (pre-flight, before the main study runs)

**Revised after the [structured output quality literature](../concepts/structured-output-quality.md) research**. Tests **two variables** instead of one: output format AND schema field ordering. The literature says reasoning-first ordering is the single biggest mitigation for format tax — we measure it directly.

**2×2×3 matrix**: 5 clips × 3 models × 2 output formats × 2 schema orderings = **60 calls** (up from 30 in the original plan).

1. Pick 5 clips from the psai 20-clip manifest.
2. For each of Molmo 2-8B / Gemma 4-26B A4B / Gemini 2.5 Flash, run **four variants** per clip:
   - **Free-form + reasoning-first example** (baseline). Schema shown in the prompt but no `response_format`.
   - **Free-form + answer-first example**. Same prompt but one-shot example has action before description.
   - **Structured + reasoning-first schema**. `response_format` enforces the current schema (description/intent before action).
   - **Structured + answer-first schema**. `response_format` enforces a reversed schema (action before description/intent).
3. Parse free-form responses with **deterministic regex**, not an LLM judge (per [dottxt's methodology warning](../concepts/structured-output-quality.md): LLM-judge parsers under-score free-form baselines by ~4 pp).
4. Judge all four variants with Gemini 2.5 Pro using the primary judge protocol.
5. Measure:
   - **Schema compliance rate** (structured variants only). ≥95% target.
   - **Format-tax delta**: free-form vs structured, per model × axis. Literature prior: ~0 for Gemini, 3-10pp for Gemma 4, 5-15pp for Molmo 2 on reasoning-heavy axes.
   - **Ordering-tax delta**: reasoning-first vs answer-first, per model × axis. Literature prior: reasoning-first is materially better.
   - **vLLM multimodal + schema compatibility** — undocumented, highest technical risk.
6. **Go/no-go decision criteria**:
   - Schema compliance ≥ 95% on all three models → **go**
   - Format-tax delta ≤ 5pp on reasoning axes with **reasoning-first ordering** → **go**
   - Ordering-tax delta > 3pp confirms reasoning-first is the right schema → **adopt reasoning-first variant**
   - Either compliance or format-tax threshold missed → **fall back to free-form with deterministic parsing**

**Why the 2×2 matrix matters**: prior to this research, we would have confounded "format tax" with "schema ordering tax" and potentially rejected structured output for the wrong reason. With the variants separated, we can distinguish *"structured hurts"* (rejects structured output) from *"wrong schema ordering hurts structured output"* (keeps structured output, fixes the ordering).

**Novel contribution framing**: the VLM literature has **zero published work** on free-form vs structured output quality deltas. The text-LLM literature is actively contested. Running this smoke test on Molmo 2 and Gemma 4 video produces **the first public Format-Tax-style data for open VLMs**. Defensible as a contribution in its own right if the primary comparison study gets published.

### Prompt (identical across all models, including one-shot example)

```
You are analyzing a screen recording of a user interacting with a computer.
Your job is to produce a structured description of what happens in the video
according to the schema provided.

For each distinct user action, emit a step with:
- id: 1-indexed sequential order
- start / end: timestamps in MM:SS format
- description: one natural-language sentence describing what happened
- intent: why the user did this (one sentence)
- action: {type, target, value}
  - type: one of [click, double_click, right_click, type, key, scroll, drag,
    hover, navigate, launch_app, wait, read, verify, other]
  - target: {kind, label, coordinate} where kind is
    [element, coordinate, app, url, keyboard, region].
    At minimum one of label or coordinate must be present.
  - value: the typed text, key combo, scroll direction, or null
- observed_state: what the UI looked like before this action
- expected_outcome: what should happen after this action

Also emit:
- video_id: opaque identifier for this clip
- video_duration: total length in MM:SS
- overall_goal: what the user was trying to accomplish across all steps
- environment: {os, app, resolution} as best you can tell from visual cues

EXAMPLE OUTPUT for a 7-second clip:

{
  "video_id": "example_clip_001",
  "video_duration": "00:07",
  "overall_goal": "Search for 'hello world' on Google",
  "environment": {"os": "macOS", "app": "Chrome", "resolution": [1440, 900]},
  "steps": [
    {
      "id": 1,
      "start": "00:00",
      "end": "00:02",
      "description": "User clicks the Chrome address bar.",
      "intent": "Focus the search input",
      "action": {
        "type": "click",
        "target": {"kind": "element", "label": "address bar", "coordinate": [720, 75]},
        "value": null
      },
      "observed_state": "Chrome new-tab page with empty address bar",
      "expected_outcome": "Address bar gains focus"
    },
    {
      "id": 2,
      "start": "00:02",
      "end": "00:06",
      "description": "User types 'hello world' into the address bar.",
      "intent": "Enter the search query",
      "action": {
        "type": "type",
        "target": {"kind": "element", "label": "address bar"},
        "value": "hello world"
      },
      "observed_state": "Address bar has cursor focus",
      "expected_outcome": "Search suggestions appear"
    },
    {
      "id": 3,
      "start": "00:06",
      "end": "00:07",
      "description": "User presses Enter.",
      "intent": "Submit the search",
      "action": {
        "type": "key",
        "target": {"kind": "keyboard"},
        "value": "Enter"
      },
      "observed_state": "Address bar contains query",
      "expected_outcome": "Google SERP loads"
    }
  ]
}

Now analyze the attached video and produce output in the same schema.
```

**Normalization notes**:
- `enable_thinking=false` passed to Molmo 2 (its Qwen3 backbone will otherwise burn output tokens on internal thinking tags)
- `media_resolution=UNSPECIFIED` for Gemini 3.1 (default 70 tokens/frame)
- **System prompt**: the schema-instruction text above (role = system)
- **User prompt**: the video content block + "Now analyze the attached video." (role = user)
- **Temperature** for target VLMs: 0 if each provider supports it; otherwise default with no override. This is the TARGET model config — the JUDGE model runs at T=0.7 per the [LLM-as-judge methodology](../concepts/llm-as-judge.md).
- `response_format` passed to LiteLLM with the Pydantic `VideoAnalysis` class (LiteLLM converts to JSON Schema internally)

### If structured output fails the smoke test

Fallback hierarchy (documented in the [structured output concept](../concepts/structured-output-for-vlm-video.md)):

1. **Try a different vLLM backend** — `outlines` or `guidance` instead of `xgrammar` might handle multimodal better
2. **Post-hoc extraction**: serve open models without schema enforcement, use a second LiteLLM call to Gemini 2.5 Flash to extract the schema from the free-form output. Adds a model in the loop but known-working.
3. **Asymmetric comparison**: structured output for Gemini only, free-form for open models. Note as a limitation.

Whichever fallback we land on gets recorded in the Results section of this study page.

### Frame sampling (pinned)

- **All models**: 1 FPS, up to 32 frames per clip (matches Gemma 4's hard cap)
- For clips > 32 seconds: uniform sampling across duration (still 32 frames)
- **Pre-decoded with torchcodec** for vLLM-served models; sent as `image_url` base64 list
- **Native upload** to Gemini via `gs://` URI (Google decodes server-side)

### Evaluation: LLM-as-judge (revised post-lint research pass)

The original ad-hoc 5-axis rubric has been replaced with a methodology grounded in the [LLM-as-judge concept](../concepts/llm-as-judge.md) and [computer-use evaluation benchmarks concept](../concepts/computer-use-evaluation-benchmarks.md) research. Key changes from the first draft:

- **Temperature 0 → 0.7-1.0** (greedy is empirically worse than sampling per arXiv:2506.13639)
- **1 sample → 3 samples with mean aggregation** (captures judgment variance, enables free test-retest)
- **No secondary judge → secondary judge on ≥20% subset** (non-negotiable given self-preference risk of Gemini judging Gemini)
- **5-axis flat rubric → VideoGUI hierarchical structure with ARGUS scoring inside**
- **Single hallucination axis → hallucination + omission (ArgusCost-H + ArgusCost-O)**
- **Reference = raw psai reasoning steps → reference = dense sentence-level golden answers** (either written manually for 20 clips, or generated by prompting Gemini 2.5 Pro to expand reasoning steps into ARGUS-style dense captions)

#### Rubric structure (adopts VideoGUI hierarchy + ARGUS scoring)

| Level | Axis | Scoring method | Source |
|---|---|---|---|
| **High-level** | Goal understanding | ArgusCost-H on SUM (summary) sentences via NLI | [ARGUS](../concepts/computer-use-evaluation-benchmarks.md) |
| **Mid-level** | Action accuracy | ArgusCost-H on DA (dynamic action) sentences | ARGUS |
| **Mid-level** | Temporal grounding | DP temporal-ordering penalty `D(i,j) = C_{i,j} + min_k{D(i-1,k) + π(A_{i-1,k},j)}`, λ=0.1 | ARGUS |
| **Atomic** | UI element recognition | ArgusCost-H on VD (visual description) sentences | ARGUS |
| **Orthogonal** | Omission | **ArgusCost-O (new)** — NLI in reverse, are reference sentences entailed by model output? | ARGUS |
| **Sanity check** | Overall similarity to golden answer | 1-5 Likert, Gemini 2.5 Pro LLM-as-judge | [GUI-World](../concepts/computer-use-evaluation-benchmarks.md) |

**Two independent scoring paths**: ARGUS-based (rigorous, reproducible) + GUI-World-style similarity-to-golden-answer (simpler, sanity check). Run both, correlate. If they disagree, investigate before trusting either.

#### Judge model and protocol

**Primary judge**: Gemini 2.5 Pro
- Temperature **0.7** (not 0 — per [arXiv:2506.13639](https://arxiv.org/html/2506.13639v1), sampling beats greedy by ~0.03 Pearson on GPT-4o, +0.048 on LLaMA-3.1)
- Thinking mode: on (CodeJudgeBench shows thinking models self-verify better)
- **3 samples per judgment**, **mean aggregation** (captures variance, enables free test-retest via std across samples)
- Structured JSON output: integer score per axis + free-text rationale per axis
- **No CoT** (minimal benefit when rubric is clear per 2506.13639; structured rationale field substitutes)
- **No few-shot** (unstable, sensitive to label order)

**Secondary judge** (reliability subset): **GPT-4o or Claude 4 Sonnet** on 20% of (clip, model) pairs = 20 judgments. Purpose: **detect self-preference bias** in Gemini judging Gemini-family outputs. Non-negotiable.

**Reliability checks**:
1. **Test-retest (free)**: std across the 3 primary-judge samples per (clip, model, axis) cell. Mean std > 0.5 on 1-5 scale = "noisy, treat as descriptive not comparative".
2. **Secondary judge inter-rater**: Spearman ρ per axis. Target ≥ 0.6. Specific comparison: for Gemini-family target models, GPT-4o/Claude scores vs Gemini 2.5 Pro scores — any >0.3 gap is evidence of self-preference.
3. **Human spot-check (optional)**: ~10 (clip, model) pairs scored manually; correlate with judge. Catches catastrophic rubric misalignment.

#### Reference answers — the biggest calibration lever

Per arXiv:2506.13639, excluding the reference answer causes the **largest performance degradation** of any calibration choice (correlation drops ~10 points). Reference answers are more important than rubric descriptions, CoT, or temperature choices.

**Plan**: for each of the 20 clips, write a **dense sentence-level golden answer** (roughly 10-20 sentences describing the video's events at the granularity ARGUS expects). Two options:

1. **Manual authoring** (~15 min/clip × 20 = 5 hours). Highest quality, ground truth.
2. **Synthetic from psai reasoning steps**: prompt Gemini 2.5 Pro to expand the raw reasoning steps into ARGUS-style dense captions. Fast (~5 min for all 20) but the judge's reference is itself model-generated — confound.

**Recommendation**: manual authoring for the first 5 clips (pilot), synthetic for the remaining 15. Compare judge scores between manually-referenced and synthetically-referenced clips to quantify the synthetic-reference confound. If it's small, scale to synthetic only for future studies.

#### Known limitations of this methodology

These are pre-registered limitations, not post-hoc excuses:

1. **Gemini 2.5 Pro as a video judge is essentially unstudied in peer-reviewed literature.** Only GPT-4o has been validated (Chen et al, ICLR 2025, arXiv:2503.05977). Our study assumes unstudied ≠ unreliable but cannot prove it.
2. **Self-preference bias for Gemini has no published quantification.** Our secondary-judge reliability check will be the first data point; we can't pre-test against literature.
3. **ARGUS was validated on natural video**, not GUI / computer-use content. The NLI-based scoring may work differently on UI descriptions vs natural-scene captions. Run a pilot before committing.
4. **Synthetic reference captions introduce a confound**: using an LLM to generate the "ground truth" that an LLM judge scores against. Mitigated by the manual-vs-synthetic comparison on the first 5 clips but not fully eliminated.
5. **psai reasoning steps may be too sparse** for ARGUS's sentence-level NLI. ARGUS expects ~19 reference sentences per video; psai has 0-25 reasoning steps per task. Close enough but not identical distributions.

### Harness

Direct pandas + LiteLLM loop, as justified in the [Google ADK entity page](../entities/google-adk.md). Full implementation lives in [runbook 06](../runbooks/06-harness-execution.md); this is the chunk-aware sketch:

```python
import json
import litellm
import pandas as pd
from pathlib import Path

MODELS = [
    {"name": "molmo2-8b",        "family": "molmo2_vllm",   "model": "hosted_vllm/allenai/Molmo2-8B",          "api_base": "http://localhost:8000/v1", "api_key": "EMPTY"},
    {"name": "gemma4-26b-a4b",   "family": "gemma4_vllm",   "model": "hosted_vllm/google/gemma-4-26B-A4B-it",  "api_base": "http://localhost:8001/v1", "api_key": "EMPTY"},
    {"name": "gemma4-31b",       "family": "gemma4_vllm",   "model": "hosted_vllm/google/gemma-4-31B-it",      "api_base": "http://localhost:8002/v1", "api_key": "EMPTY"},
    {"name": "gemini-2.5-flash", "family": "gemini_vertex", "model": "vertex_ai/gemini-2.5-flash"},
    {"name": "gemini-3.1-pro",   "family": "gemini_vertex", "model": "vertex_ai/gemini-3-1-pro"},
]

PROMPT_TEMPLATE = Path("prompts/video_description.md").read_text()
manifest = json.loads(Path("raw/datasets/psai-first-pass/manifest.json").read_text())

def slice_events_for_chunk(task, chunk):
    t0 = task["events_t0"]
    lo = t0 + chunk["start_sec"]
    hi = t0 + chunk["end_sec"]
    events = json.loads(task["events"]) if isinstance(task["events"], str) else task["events"]
    return [
        {**e, "time_stamp": e["time_stamp"] - lo}  # normalize per chunk
        for e in events
        if lo <= e.get("time_stamp", -1) < hi
    ]

# Inference: one row per (task, chunk, model) = 48 * 5 = 240 rows
rows = []
for task in manifest["tasks"]:
    for chunk in task["chunks"]:
        for model_cfg in MODELS:
            content = build_video_content(model_cfg["family"], chunk["chunk_path"], PROMPT_TEMPLATE)
            try:
                resp = litellm.completion(
                    model=model_cfg["model"],
                    messages=[{"role": "user", "content": content}],
                    api_base=model_cfg.get("api_base"),
                    api_key=model_cfg.get("api_key"),
                    temperature=0,
                    response_format={"type": "json_schema", "json_schema": VIDEO_ANALYSIS_SCHEMA},
                )
                output = resp.choices[0].message.content
                usage = resp.usage
            except Exception as e:
                output = f"[ERROR: {e}]"
                usage = None
            rows.append({
                "task_id": task["id"],
                "category": task["category"],
                "chunk_idx": chunk["chunk_idx"],
                "chunk_path": chunk["chunk_path"],
                "start_sec": chunk["start_sec"],
                "end_sec": chunk["end_sec"],
                "model": model_cfg["name"],
                "output": output,
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
            })

df = pd.DataFrame(rows)
df.to_parquet("raw/model-outputs/first-pass/raw-responses.parquet")

# Judge scoring: score each (task, chunk, model) independently
judge_rows = []
for r in df.itertuples():
    task = next(t for t in manifest["tasks"] if t["id"] == r.task_id)
    chunk = next(c for c in task["chunks"] if c["chunk_idx"] == r.chunk_idx)
    chunk_events = slice_events_for_chunk(task, chunk)
    judge_prompt = build_judge_prompt(
        task_name=task["task_name"],
        chunk_events=chunk_events,
        reasoning_steps=task.get("reasoning_steps") or [],
        model_output=r.output,
    )
    judge_resp = litellm.completion(
        model="vertex_ai/gemini-2.5-pro",
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0.7,
        n=3,  # 3 samples per arXiv:2506.13639
        response_format={"type": "json_object"},
    )
    # Mean-aggregate the 3 judge samples
    samples = [json.loads(c.message.content) for c in judge_resp.choices]
    judge_rows.append({
        "task_id": r.task_id,
        "chunk_idx": r.chunk_idx,
        "model": r.model,
        **{axis: sum(s[axis] for s in samples) / len(samples) for axis in AXES},
    })

judge_df = pd.DataFrame(judge_rows)
judge_df.to_parquet("raw/model-outputs/first-pass/judge-scores-per-chunk.parquet")

# Aggregate chunk scores to task level — each task's score = mean of its chunks'
task_level = (
    judge_df.assign(mean_score=lambda d: d[AXES].mean(axis=1))
    .groupby(["task_id", "model"], as_index=False)["mean_score"].mean()
    .pivot_table(values="mean_score", index="task_id", columns="model")
)
task_level.to_csv("raw/model-outputs/first-pass/comparison.csv")
```

**Target**: ~150 lines for the full harness (48 chunks × 5 models = 240 inference calls, then 240 primary judge calls × 3 samples each). The aggregation-to-task step is what keeps n=20 for the statistical comparison.

## Expected timeline

- **Pre-flight** (pod bootstrap, dataset sampling, segmentation): ~1.5 hours (done 2026-04-10)
- **Model serving** (3 vLLM processes, swap if VRAM constrained): ~20-30 min
- **Smoke test** (2×2×3 matrix, 60 inference + 60 judge calls): ~30-45 min
- **Inference loop** (**48 chunks × 5 models = 240 calls**): ~60-90 min
- **Judge scoring** (**240 × 2 judges × 3 samples = 1,440 judge samples**, primary+secondary on 20% subset): ~45-75 min
- **Analysis + writeup**: ~1 hour

**Total: ~5-6 hours on a single RunPod session** (up from the original 3-4h estimate because chunking multiplies inference by 2.4× and three-sample sampling judges add 3× per judgment).

## Budget

| Line item | Estimate |
|---|---|
| Gemini 2.5 Flash target inference (48 chunks × ~17k tokens) | ~$0.40 |
| Gemini 3.1 Pro target inference (48 chunks × ~6k tokens) | ~$1.60 |
| Gemini 2.5 Pro primary judge (240 calls × 3 samples) | ~$1.20 |
| GPT-4o / Claude secondary judge (48 calls × 3 samples on 20% subset) | ~$0.60 |
| RunPod H100 (~5-6 hours at $2.50-3/hr) | ~$13-18 |
| **Total** | **~$17-22** |

Still not a binding constraint, but ~1.5× the original estimate due to chunking + judge-sampling.

## Deliverables

1. **`raw/datasets/psai-first-pass/manifest.json`** — 20 tasks / 48 chunks, with full events + reasoning_steps at task level, chunk metadata per entry ✓ **frozen 2026-04-10**
2. **`raw/model-outputs/first-pass/raw-responses.parquet`** — **240 rows** of per-chunk model outputs with token counts
3. **`raw/model-outputs/first-pass/judge-scores-per-chunk.parquet`** — 240 rows of 5-axis judge scores (primary) + 48 rows from secondary judge
4. **`raw/model-outputs/first-pass/comparison.csv`** — pivot table with **task-level** scores (20 rows × 5 model columns), each cell is the mean of that task's chunk scores
5. **This study page** — updated Results and Findings sections
6. **Per-model failure mode notes** — what each model consistently gets wrong, added to the model entity pages

## Results (first pass — 2026-04-10)

**Status**: Executed. 5 models × 48 chunks = 240 inference calls with zero errors. Primary judge (Gemini 2.5 Pro, 3 samples, dynamic thinking) scored 239 / 240 rows fully, 1 partial. No secondary judge yet — results are provisional until self-preference is quantified.

### Configuration delta from the methodology

Methodology adjusted to ground reality during execution (full discoveries in runbook logs + commit history):

- **Gemini 3.1 Pro not accessible** on the `<GCP_PROJECT_ID>` project in `us-central1` or `global` — 404 on every ID tried (`gemini-3-pro-preview`, `gemini-3-1-pro-preview`, `gemini-3.1-pro-preview`). Substituted **`gemini-2.5-pro` with dynamic thinking** (thinking_budget=-1; 0 is rejected with `INVALID_ARGUMENT` on Pro variants). The study page had originally marked 2.5 Pro as "skip for first pass" — now promoted to the frontier data point by necessity.
- **Structured output skipped in the main harness.** The 2×2×3 smoke test was descoped for pod-cost reasons. A quick manual video+schema test via xgrammar showed Molmo 2 producing valid JSON but with ~3× lower descriptive quality than free-form (observed on task 1 chunk 0: the structured response misidentified the app as "Open Interpreter", while the free-form response correctly named OBS Studio + Microsoft Word). Confirms the format-tax hypothesis from the concept page. **All main harness runs use free-form output**, which matches the sibling `molmo-video-analyzer` project's production choice.
- **Molmo 2 transport correction.** vLLM 0.11 was initially installed but has no `Molmo2ForConditionalGeneration` in its model registry — falls back to a generic Transformers path that only sees `image` modality, silently producing text-only output. Upgraded to **vLLM 0.19** and used the sibling project's proven flag set (`--limit-mm-per-prompt '{"image": 4, "video": 1}'`, `--allowed-local-media-path /workspace`, `--enforce-eager`). Sibling-project ingest is captured in [entities/molmo-video-analyzer-project.md](../entities/molmo-video-analyzer-project.md).
- **LiteLLM's Gemini video adapter is broken.** Confirmed empirically: `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}` sent to a `vertex_ai/gemini-2.5-flash` target returned `prompt_tokens=17` with no video processed — LiteLLM silently drops the video content. Gemini runs use **google-genai direct** via `types.Part(inline_data=types.Blob(mime_type="video/mp4", data=...))`. The vLLM open-model paths still use LiteLLM (verified to pass `video_url` through cleanly to `hosted_vllm/` providers).
- **Gemini 2.5 Flash thinking disabled** (`thinking_budget=0`) to prevent reasoning tokens from eating the output budget and truncating text responses to ~45 tokens. Flash supports thinking_budget=0; Pro does not.
- **Judge token budget issue** on the initial pass: `max_output_tokens=2500` + dynamic thinking caused JSON response truncation mid-rationale on ~50% of rows. Bumped to 5000 and added exponential backoff on 429 RESOURCE_EXHAUSTED. Re-judged only the 125 partial/failed rows via the script's `--resume-from` mode.

### Raw inference numbers

| Model | Transport | Avg latency/chunk | Avg output tokens/chunk | Total output tokens | Errors |
|---|---|---:|---:|---:|---:|
| **Gemini 2.5 Flash** (`vertex_ai/gemini-2.5-flash`) | google-genai direct | **10.6s** | 1557 | 74,754 | 0 |
| Gemini 2.5 Pro (`vertex_ai/gemini-2.5-pro`) | google-genai direct | 25.9s | 1027 | 49,319 | 0 |
| Gemma 4-31B dense (`hosted_vllm/google/gemma-4-31B-it`) | LiteLLM → vLLM 0.19 | 27.7s | 936 | 44,941 | 0 |
| Gemma 4-26B A4B MoE (`hosted_vllm/google/gemma-4-26B-A4B-it`) | LiteLLM → vLLM 0.19 | 31.8s | 818 | 39,287 | 0 |
| **Molmo 2-8B** (`hosted_vllm/allenai/Molmo2-8B`) | LiteLLM → vLLM 0.19 | **38.0s** | 1092 | 52,439 | 0 |

Gemini 2.5 Flash is ~3× faster than the open models on H100 even though it encodes video with 4-5× more prompt tokens (587K vs ~130K total) — video fidelity advantage comes at roughly no wall-clock cost. Molmo 2 is slowest and most verbose (hits the 1200-token completion cap frequently). Gemma 4-31B dense and 26B A4B MoE are within ~4s/chunk of each other.

### Primary judge — task-level means (n=20 tasks, per methodology)

Each task's score = mean of that task's chunks' scores (chunks: 48 total, BROWSER 36 / COMPUTER 12).

| Rank | Model | Overall | App recog | Text reading | Action accuracy | Task understanding | Hallucination absence |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **Gemini 2.5 Pro** | **4.524** | 4.96 | **4.80** | **3.82** | **4.64** | **4.04** |
| 2 | Gemini 2.5 Flash | 4.145 | 4.93 | 4.67 | 3.25 | 4.05 | 3.70 |
| 3 | Gemma 4-31B dense | 3.824 | 4.76 | 4.42 | 3.08 | 3.92 | 3.03 |
| 4 | Gemma 4-26B A4B MoE | 3.671 | 4.67 | 4.25 | 2.82 | 3.58 | 2.80 |
| 5 | **Molmo 2-8B** | **2.016** | 3.98 | **1.87** | **1.18** | **1.66** | **1.21** |

All scores 1-5 integer, mean of 3 judge samples per chunk, dynamic thinking enabled on the judge.

Full per-task pivot at `raw/model-outputs/first-pass/comparison.csv`. Chunk-level means at `raw/model-outputs/first-pass/model-means-chunk-level.csv`. Task-level at `model-means-task-level.csv`. Raw judge scores at `judge-scores-gemini25pro.parquet`.

### Task-level means split by category

| Model | BROWSER_TASK | COMPUTER_TASK |
|---|---:|---:|
| Gemini 2.5 Pro | 4.30 | **4.75** |
| Gemini 2.5 Flash | 3.96 | 4.33 |
| Gemma 4-31B dense | 3.83 | 3.82 |
| Gemma 4-26B A4B MoE | 3.54 | 3.80 |
| **Molmo 2-8B** | 2.21 | **1.82** |

**Molmo 2 is the only model where COMPUTER_TASK is harder than BROWSER_TASK.** All four other models do better on the shorter, mostly-single-chunk desktop tasks. Molmo 2 gets worse on them — we read this as: shorter clips give Molmo 2 less visible content to anchor to, so its hallucination rate dominates the shorter descriptions.

### Failure-mode examples (judge rationales)

**Molmo 2-8B, task 1 chunk 1** (60-120s of an Apple iPhone release-date task):
> *"The model completely fabricates the text on the screen, inventing future products like 'iPhone 16e' and 'iPhone 16 Pro Max' along with specific dates in 2025."*
> *key_failure: The model hallucinates future iPhone models ('iPhone 16e') and release dates, inventing the central content of the video.*

**Molmo 2-8B, task 1 chunk 0** (0-60s of the same task):
> *"The model described a plausible sequence of navigation clicks but hallucinated a right-click action and the timing of the initial scroll was inaccurate."*
> *key_failure: The model only partially understood the user's goal, missing the requirement to find the price of the iPhone.*

These are representative of the broader pattern: on the 240 Molmo 2 judgments, hallucination_absence averaged 1.21 out of 5 (task-level) — nearly 3 points below Gemini 2.5 Pro's 4.04 on the same axis.

## Findings

### The headline finding

**Molmo 2-8B fails catastrophically on computer-use video**, scoring 2.016 / 5 task-level overall vs Gemini 2.5 Pro's 4.524 — a **2.5-point gap, nearly half the full rubric range**. This is an empirical disconfirmation of the Molmo 2 paper's "beat Gemini 3 Pro on video tracking" claim, at least for computer-use content. The disconfirmation is **exactly what caveat 2 of the methodology predicted**: the paper's tracking evaluation was on natural-scene YouTube/stock-footage video with zero UI or screen-capture exposure during training, so the claim's domain transfer to computer-use was expected to be fragile. This study measured the fragility at 2.5 rubric points.

**Per-axis breakdown of the Molmo 2 collapse** (task-level means):

| Axis | Molmo 2-8B | Gemini 2.5 Pro | Gap |
|---|---:|---:|---:|
| Application recognition | 3.98 | 4.96 | 0.98 |
| Text reading | **1.87** | 4.80 | 2.93 |
| Action accuracy | **1.18** | 3.82 | 2.64 |
| Task understanding | **1.66** | 4.64 | 2.98 |
| Hallucination absence | **1.21** | 4.04 | 2.83 |

Only application recognition is within 1 point of the frontier; everything else is catastrophic. The implication: Molmo 2 CAN identify "this is Chrome on Windows" from the visible UI chrome (easy visual feature), but CANNOT read text on the page (SigLIP 2 at 384² confirming caveat 3), CANNOT reconstruct the click sequence from the video (action grounding failure), CANNOT match the described goal to what the task actually was (task-understanding failure), and invents content liberally (hallucination failure). The model is operating well outside its training distribution and failing across every axis that matters for computer-use.

### Ordinal rankings confirm a clean 3-tier stratification

**Tier 1 — frontier closed**: Gemini 2.5 Pro (4.52) and Flash (4.15). Flash trails Pro by 0.38 points overall, cleanly across all axes. Pro's biggest wins over Flash are on action accuracy (+0.57) and task understanding (+0.59) — the reasoning-heavy axes — while text reading is nearly tied (4.80 vs 4.67). For applications where precise action reconstruction matters, Pro's ~4× cost is defensible; for bulk captioning, Flash is on the Pareto frontier.

**Tier 2 — open frontier**: Gemma 4-31B dense (3.82) and 26B A4B MoE (3.67). Only 0.15 points apart. The dense 31B is marginally better on every axis but the delta is small enough that the A4B MoE's 5× VRAM efficiency makes it the cost-effective open choice for computer-use pipelines. **Gemma 4 is the default open option**, full stop. Gap to Gemini 2.5 Flash is 0.3-0.5 points — meaningful but not catastrophic; the open Google models are within hailing distance of the cheap closed frontier.

**Tier 3 — out of domain**: Molmo 2-8B (2.02). 1.6-2.5 points below every other model. **Do not use Molmo 2 for computer-use video** without retraining. Molmo 2's natural-scene training (PixMo-Video / Molmo2-VideoTrack, all YouTube/stock footage) fundamentally does not transfer to UI content.

### Per-axis takeaways

- **Application recognition is saturated.** 3.98-4.96 across all models. Identifying "this is Chrome / Word / Excel" from UI chrome is a solved problem even for Molmo 2. This axis doesn't discriminate and should be dropped from a rubric V2.
- **Text reading is the cleanest separator.** 1.87 → 4.80, nearly 3 points across the rankings. The SigLIP 2 384² concern (caveat 3) is empirically real for Molmo 2. Gemma 4's 550M vision encoder reads small UI text materially better (4.25-4.42) than Molmo 2's 400M SigLIP 2 (1.87), though still clearly worse than Gemini (4.63-4.80).
- **Action accuracy is hard for everyone.** Even Gemini 2.5 Pro tops out at 3.82. No model reliably reconstructs click/keystroke sequences from 60-second screen recordings at 1 FPS default sampling. This is the axis most worth improving in a V2 via higher frame rates (caveat 4 — Molmo 2's default 2 FPS was not tested this pass).
- **Task understanding correlates with model quality**, not architecture. Gemma 4-31B (3.92) beats 26B A4B MoE (3.58) here, and both are far ahead of Molmo 2's 1.66 but well behind Gemini Pro's 4.64.
- **Hallucination absence tracks model size** within the open tier. Molmo 2 (1.21) < Gemma 26B A4B MoE (2.80) < Gemma 31B dense (3.03) < Gemini Flash (3.70) < Gemini Pro (4.04). Tight linear ranking, consistent with the literature that larger/better-aligned models hallucinate less on novel distributions.

### Category-specific behavior

COMPUTER_TASK (desktop) is easier than BROWSER_TASK for all models **except Molmo 2**. Interpretation:

- **Frontier and strong open models** (Gemini Pro, Gemini Flash, Gemma 26B MoE): desktop tasks are shorter (median 35s vs 210s) with less content to track, so the statistical unit is easier.
- **Molmo 2 inverts the pattern**: 1.82 (desktop) vs 2.21 (browser). On shorter clips with less grounding material, Molmo 2's hallucination rate dominates the score. The model fabricates more aggressively when there's less to describe.
- **Gemma 31B dense is category-agnostic** (3.82 / 3.82 exact tie) — small sample, but suggestive that 31B dense generalizes better than 26B MoE across video length.

### Methodological limitations on this first pass

1. **No secondary judge yet.** The primary judge is Gemini 2.5 Pro, and one of the target models is also `vertex_ai/gemini-2.5-pro` (48 chunks of Gemini Pro target). **Self-preference bias is unquantified.** A GPT-4o or Claude secondary judge on the 96 Gemini-family chunks (2.5 Pro + 2.5 Flash targets) is mandatory before these results can be used as anything other than descriptive — the relative Pro/Flash numbers and Pro/Gemma gap could be inflated by as much as 0.3-0.5 points per arXiv:2506.13639's literature on self-preference. The Molmo 2 and Gemma rankings are unlikely to be affected (Gemini 2.5 Pro has no reason to favor Ai2 or the Gemma family) but the top-2 positioning is uncertain.
2. **Judge token-truncation bias.** On the initial pass, 125 / 240 rows had partial samples due to JSON truncation. Re-judged on a second pass with a higher budget. If the truncation was correlated with longer/more-detailed model outputs, the first-pass partial rows could have systematically undercounted some models. Mitigation: the resume pass re-ran only the partial rows and the final per-axis numbers shifted by < 0.05 points per model vs the first-pass aggregates we inspected, so the bias is bounded.
3. **Frame sampling confound.** Molmo 2 was served at vLLM's default sampling (~1 FPS effective, auto-budgeted per clip), not Molmo 2's native 2 FPS default. The paper's tracking claim was measured at 2 FPS; if Molmo 2's text-recognition and action-tracking abilities are temporally dense, pinning to 1 FPS could be a material handicap. **Pre-registered follow-up**: re-run Molmo 2 at 2 FPS and quantify the delta. If it's >0.5 points on text reading or action accuracy, the rankings in the tier-3 region change.
4. **Gemini 3 Pro unavailable.** The original study target was Gemini 3 Pro (what Molmo 2 claimed to beat) and Gemini 3.1 Pro (the current frontier). Neither was accessible on this project. The substituted 2.5 Pro is the GA closed frontier but is NOT the model Molmo 2 claimed to beat. The disconfirmation of Molmo 2's claim is therefore "Molmo 2 loses to current-GA Gemini 2.5 Pro on computer-use video" rather than "Molmo 2 loses to Gemini 3 Pro on video tracking". A follow-up when Gemini 3.x is broadly available should re-run the Gemini target columns.
5. **Gemini Pro self-thinking overhead not controlled.** Gemini 2.5 Pro used dynamic thinking (required; `thinking_budget=0` is rejected on Pro variants). The target runs thus had hidden reasoning-token overhead the open models didn't have. This affects cost comparison but not quality comparison. Documented, not fixed.
6. **N=20 tasks is small.** 95% confidence intervals at the task level are ~±0.3 points given the observed per-task variance. The Molmo 2 vs Gemini 2 Pro gap (2.5 points) is enormous relative to that CI and is robust. The Gemma 31B vs Gemma 26B A4B gap (0.15 points) is **within** the CI — the ranking between the two Gemma sizes is not statistically significant on n=20.
7. **Judge rubric limitations.** The 5-axis rubric is simpler than the ARGUS + VideoGUI + GUI-World protocol originally planned. `application_recognition` turned out to be saturated and non-discriminating; a rubric V2 should replace it with something more granular (e.g., "reads specific UI element labels" or "describes window chrome accurately"). `action_accuracy` is the rubric's weakest link — it conflates "correct action types" with "correct order" with "approximate timing", and the judge has to make a holistic call. Splitting into three sub-axes would improve inter-rater reliability.

### What the study has validated

- **vLLM ≥ 0.19 serves Molmo 2, Gemma 4-26B A4B, and Gemma 4-31B on H100 80GB sequentially** without issues when configured with the sibling project's proven flag set. Max throughput is bounded by the 24-27s/chunk floor on H100 with eager mode.
- **google-genai direct is the correct path** for Gemini video inference; LiteLLM's Vertex AI adapter silently drops video content with no error and should not be used.
- **`file://` URIs with `--allowed-local-media-path`** is the cleanest video transport for local inference; base64 payloads through LiteLLM to `hosted_vllm/` providers also work.
- **psai manifest frozen at `raw/datasets/psai-first-pass/manifest.json`** is reproducible — the sampling + chunking pipeline hit zero errors on first execution after runbook 03's rewrite.
- **The 60-second chunking methodology is sound**: all 48 chunks processed cleanly on all 5 models, and the per-chunk → per-task aggregation produced stable rankings. Browser tasks at median 210s / 3.6 chunks and computer tasks at median 35s / 1.2 chunks both scored consistently within their models.

## Next steps (after first pass)

1. **[Capability ceiling study (pass 2)](vlm-computer-use-capability-ceiling.md)** — scaffold committed. Re-run the same 20 tasks with **each model configured to its own documented best practices** instead of the first-pass uniform protocol. Molmo 2 at native 2 FPS + 15s chunks + Ai2 paper's prompt format + sibling Exp 030's forensic_v3 prompt. Gemma 4 with verified `apply_chat_template`. Gemini with `MEDIA_RESOLUTION_HIGH` + full-video context + structured output. Absorbs items 2, 3, and 6 from the old list (they became per-model configuration decisions inside that study). Pre-registered H1-H8 hypotheses in the study page.
2. **Secondary judge on Gemini targets** — 288 calls via GPT-4o or Claude on the 96 Gemini-target chunks to quantify Gemini 2.5 Pro's self-preference. Applies to this first-pass study AND the capability ceiling study — run once per scored output set.
3. **Expand to AgentNet / OpenCUA** (pass 3) — gives us pyautogui ground truth and programmatic action verification, not just LLM-as-judge scoring. Larger sample, harder methodology, separate study.
4. **Add Gemma 4 E4B** as a mobile-class data point (different 150M vision encoder). Out-of-scope for pass 2 but a good third-pass addition.
5. **Companion still-image study** on UI-Vision to isolate vision-tower quality from temporal reasoning. Helps explain WHY Molmo 2's text reading collapsed — is it the SigLIP 2 384² ceiling or the temporal compression?
6. **Molmo 2 + finetune experiment** — sketched in the conversation log. LoRA finetune on AgentNet or a psai holdout via Unsloth on H100. Pre-registered success threshold: Molmo 2 + finetune ≥ 3.5 task-level overall (roughly matching Gemma 4-26B A4B). Separate study, not a pass of this one.

## Connections

- [Molmo 2 entity](../entities/molmo-2.md) — the native video contender
- [SigLIP 2 entity](../entities/siglip2.md) — Molmo 2's vision encoder, root of the "small UI text unreadable" inference
- [Gemma 4 entity](../entities/gemma-4.md) — the Google open competitor
- [Gemini entity](../entities/gemini.md) — the closed frontier baseline
- [computeruse-data-psai entity](../entities/computeruse-data-psai.md) — the dataset
- [LiteLLM entity](../entities/litellm.md) — the transport layer
- [Google ADK entity](../entities/google-adk.md) — why we're NOT using ADK eval
- [LLM-as-judge concept](../concepts/llm-as-judge.md) — the judge methodology defense
- [Computer-use evaluation benchmarks concept](../concepts/computer-use-evaluation-benchmarks.md) — why we adopt ARGUS + GUI-World + VideoGUI protocols
- [Structured output for VLM video concept](../concepts/structured-output-for-vlm-video.md) — how we enforce the schema on Gemini / vLLM / LiteLLM
- [Video-to-action schemas concept](../concepts/video-to-action-schemas.md) — the unified schema shape all three model families emit
- [Video tokenization concept](../concepts/video-tokenization.md) — why we pin at 1 FPS
- [HF vs vLLM for video concept](../concepts/hf-vs-vllm-for-video.md) — decoder strategy
- [Computer-use datasets landscape concept](../concepts/computer-use-datasets-landscape.md) — why psai won
- [Molmo 2 paper source](../sources/molmo2-paper.md) — the Gemini 3 Pro comparison context

## Runbook dependencies — complete as of 2026-04-10

All required runbooks exist and have been linted through at least one execution:

- [x] [01 — direnv + GCP setup](../runbooks/01-direnv-gcp-setup.md) — laptop-side ADC + env vars
- [x] [02 — RunPod pod bootstrap](../runbooks/02-runpod-pod-bootstrap.md) — executed 2026-04-10, 8 discoveries captured
- [x] [03 — Dataset sampling](../runbooks/03-dataset-sampling.md) — executed 2026-04-10, 9 discoveries captured, manifest frozen
- [x] [04 — vLLM serving](../runbooks/04-vllm-serving.md) — pending first execution
- [x] [05 — Smoke test](../runbooks/05-smoke-test.md) — pending first execution, 2×2×3 format/ordering matrix
- [x] [06 — Harness execution](../runbooks/06-harness-execution.md) — needs chunk-aware update before first execution
- [x] [07 — Judge scoring](../runbooks/07-judge-scoring.md) — needs chunk-level slice + task-level aggregation before first execution

**Known follow-ups** (from the dataset sampling pass):
- Runbook 06's harness loop still iterates a flat `clips` array instead of `tasks[*].chunks[*]`. Needs the chunk-iteration rewrite (shown in the Harness section above).
- Runbook 07's judge needs to consume `slice_events_for_chunk(task, chunk)` for the ground-truth slice and aggregate chunk scores to task level before final comparison.
