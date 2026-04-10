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

### Caveat 3: Vision encoder resolution limits (inference, not cited fact)

The claim below is an **inference** grounded in pixel arithmetic, training data gaps, and weak absolute scores on text-heavy benchmarks. **Neither the SigLIP 2 paper nor Google's Gemma 4 / Gemini documentation explicitly acknowledges this.** See the [SigLIP 2 entity](../entities/siglip2.md) for the research pass that confirms this is extrapolation.

- **Molmo 2**: SigLIP 2 So400m/14 at **384×384**, **single crop per video frame** (no tiling for video, unlike the K=24 multi-crop for images). A 1920×1080 screen downscales ~5× linearly / ~25× in pixel count. 12pt UI text (~16px at 1080p) collapses to ~3px. **Likely unreadable for small UI elements**, based on pixel arithmetic. SigLIP 2's absolute DocVQA 65.9 / InfoVQA 37.1 scores are indirect supporting evidence.
  - **Note**: higher-resolution SigLIP 2 variants exist (`siglip2-so400m-patch16-512`, NaFlex). Molmo 2 chose 384² without paper justification, likely for Molmo 1 compat. This is a study limitation we inherit, not a fundamental SigLIP 2 limit.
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

## Pending runbook dependencies

Before the first pass can run, these runbook pages need to exist:

- [ ] `runbooks/direnv-gcp-setup.md` — direnv + `gcloud auth application-default login` + VERTEXAI env vars
- [ ] `runbooks/dataset-sampling.md` — the 8-step psai selection procedure
- [ ] `runbooks/vllm-serving-molmo2-gemma4.md` — vLLM server commands for the open models
- [ ] `runbooks/harness-execution.md` — how to actually run the pandas + LiteLLM loop above
