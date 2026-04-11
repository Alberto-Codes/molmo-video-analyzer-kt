---
title: "Gemini (Google)"
type: entity
tags: [gemini, google, vlm, video, closed, api, vertex-ai, ai-studio]
created: 2026-04-10
updated: 2026-04-10
first_pass_verdict: "2.5 Pro 4.52 > 2.5 Flash 4.15 — frontier on computer-use video; 3.x not accessible on <GCP_PROJECT_ID>"
sources: [gemini-video-api-docs]
---

# Gemini (Google DeepMind)

The closed frontier VLM line from Google DeepMind. Unlike Molmo 2 and Gemma 4 (both open weights), Gemini is **API-only**. For this study, Gemini serves as the **frontier baseline** — the target the open models are chasing. Two access surfaces exist with the same SDK: **Vertex AI** (production, GCP project required) and **AI Studio** (simpler, API key only).

## Models supporting video (as of 2026-04-10)

Per the Vertex AI docs:

| Model | Video | Status | Tokens/frame (default) | Context |
|---|:---:|---|---:|---:|
| **Gemini 3.1 Pro** | ✓ | preview (current) | **70** | 1,048,576 |
| **Gemini 3 Flash** | ✓ | preview | 70 | 1,048,576 |
| **Gemini 3.1 Flash-Lite** | ✓ | preview | 70 | 1,048,576 |
| ~~**Gemini 3 Pro**~~ | ~~✓~~ | **DISCONTINUED 2026-03-26** | 70 | 1,048,576 |
| **Gemini 2.5 Pro** | ✓ | **GA** | 258 | 1,048,576 |
| **Gemini 2.5 Flash** | ✓ | **GA** | 258 | 1,048,576 |
| **Gemini 2.5 Flash-Lite** | ✓ | GA (cheapest tier) | 258 | 1,048,576 |
| **Gemini 2.0 Flash Live** | ✓ | preview | — | — |

Gemini 3 tier (3.1 Pro, 3 Flash, 3.1 Flash-Lite) are all in **preview**. Preview APIs can change behavior without notice — a risk if a study takes weeks to run.

Gemini 2.5 tier (Pro, Flash, Flash-Lite) are **GA** and stable.

> **⚠️ Operational finding (2026-04-10)**: **Gemini 3.x preview variants are not accessible on every GCP project.** On the `<GCP_PROJECT_ID>` project with both `us-central1` and `global` locations, every Gemini 3.x model ID returned 404 `NOT_FOUND` — tried `gemini-3-pro-preview`, `gemini-3-pro`, `gemini-3-0-pro`, `gemini-3-1-pro-preview`, `gemini-3.1-pro`, `gemini-3.1-pro-preview`. Access to Gemini 3 previews likely requires an allowlist or a preview enrollment the project doesn't have. **The first pass substituted Gemini 2.5 Pro** as the frontier data point — the study page had originally marked 2.5 Pro as "skip for first pass" but it became the only Pro option available.

> **⚠️ Gemini 2.5 Pro API quirk**: `thinking_budget=0` is **rejected** with `400 INVALID_ARGUMENT: "The model does not support setting thinking_budget to 0."` Pro variants require thinking to be enabled. Use `thinking_budget=-1` (dynamic) to let the model choose. Gemini 2.5 Flash supports `thinking_budget=0` (and needs it — with thinking enabled, reasoning tokens eat the `max_output_tokens` budget and text output truncates around ~45 tokens on non-trivial prompts).

## ⚠️ Gemini 3 Pro vs Gemini 3.1 Pro — naming RESOLVED

**These are distinct, sequential models — not aliases.** Resolved via Vertex AI docs 2026-04-10:

- **Gemini 3 Pro** (the preview): had its own Vertex model page, its own pricing row, its own benchmark numbers (**Video-MMMU 87.6%, ranked #1**). Released late 2025. **Discontinued on Vertex AI on 2026-03-26.** Google directs all users to Gemini 3.1 Pro.
- **Gemini 3.1 Pro**: released **February 19, 2026**. Positioned as "Google's most advanced reasoning Gemini model", adds `thinking_level=MEDIUM`, ~15% improvement over 3 Pro on reasoning (ARC-AGI-2 77.1% vs ~38% for 3 Pro). VideoMME ~87.2% (community).

**Implications for this study**:

1. **The Molmo 2 paper tested against Gemini 3 Pro (now discontinued), not 3.1 Pro.** The paper was frozen before 3.1 Pro was released. See [Molmo 2 paper source](../sources/molmo2-paper.md) for the exact benchmark table.
2. **We cannot reproduce the Molmo 2 claim** because Gemini 3 Pro no longer exists on the Vertex AI surface. Any head-to-head we run is against **a different (newer, reasoning-stronger)** Gemini model.
3. **The study has to pivot**: instead of "can we reproduce Ai2's claim", the honest framing becomes "how does Molmo 2-8B compare to the CURRENT Gemini frontier on computer-use video?" Gemini 3.1 Pro and Gemini 2.5 Pro are the practical baselines.
4. **On reasoning benchmarks, Gemini 3.1 Pro is substantially stronger than 3 Pro** (ARC-AGI-2 doubles). Video tracking is not reasoning, so it's unclear whether 3.1 is also stronger on video — possibly not, given no published video improvement. Worth explicit acknowledgment in the study methodology.

## Video constraints

- **Max length with audio**: ~45 minutes
- **Max length without audio**: ~60 minutes (1 hour)
- **Low resolution mode**: up to 3 hours (1M-context models only)
- **Default sampling**: 1 FPS
- **Custom sampling**: via `videoMetadata.fps` parameter
- **Supported formats**: mp4, mpeg, mov, avi, x-flv, mpg, webm, wmv, 3gpp

Gemini supports both the visual and audio streams of a video simultaneously — a unique capability vs Molmo 2 (vision-only) and Gemma 4 26B/31B (also vision-only). For computer-use videos with narrated screen recordings, Gemini can process the narration; the open models cannot without a separate Whisper pass.

## Token cost (`media_resolution` dial)

| `media_resolution` value | Gemini 3.x tokens/frame | Gemini 2.5 tokens/frame |
|---|---:|---:|
| `MEDIA_RESOLUTION_HIGH` | 280 | ⛔ **video-blocked; single-image only** |
| `MEDIA_RESOLUTION_MEDIUM` | 70 | — |
| `MEDIA_RESOLUTION_LOW` | 70 | 66 |
| `MEDIA_RESOLUTION_UNSPECIFIED` (default) | **70** | **258** |

**Gemini 3 defaults to ~4× cheaper per frame than Gemini 2.5** — the biggest video cost reduction in the Gemini 3 era. On Gemini 3, `MEDIUM`/`LOW`/`UNSPECIFIED` all produce 70 tok/frame; **only `HIGH` gives the 280 tok/frame bump**. The dial effectively has two states (70 vs 280), not three.

> **⛔ Operational discovery (2026-04-11)**: **`MEDIA_RESOLUTION_HIGH` is hard-blocked on video for Gemini 2.5 Flash AND Pro.** Verified empirically against `vertex_ai/gemini-2.5-flash` and `vertex_ai/gemini-2.5-pro` via the `google-genai` client: both return `400 INVALID_ARGUMENT: "Unable to submit request because the model supports HIGH media resolution only for single images"` when you pass `media_resolution=MEDIA_RESOLUTION_HIGH` alongside a video inline_data blob. The Vertex AI media_resolution docs do NOT flag this. It's an API-level restriction that only surfaces at runtime. **The dial on Gemini 2.5 video effectively has TWO states: LOW (1524 prompt tokens on a 60s psai chunk) or MEDIUM/DEFAULT (5940 prompt tokens).** HIGH is single-image only. This invalidated H3 of the [capability-ceiling study](../studies/vlm-computer-use-capability-ceiling.md#configuration-actually-used-vs-pre-registered), whose pre-registered plan had HIGH as the main tunable lever for Gemini targets. See [runbook 10a Results](../runbooks/10a-prerequisite-verifications.md#results--2026-04-10-laptop-rtx-4090) and the capability-ceiling study's Findings section "Finding A" for the full workaround analysis.

**Audio**: **32 tokens per second**, independent of video resolution.

**At the default 1 FPS sampling**:
- Gemini 3.x: ~70 tokens/sec video + 32 tokens/sec audio = ~102 tokens/sec
- Gemini 2.5: ~258 tokens/sec video + 32 tokens/sec audio = ~290 tokens/sec

**A 60-second clip**:
- Gemini 3.x: ~6,000 tokens (video+audio)
- Gemini 2.5: ~17,000 tokens (video+audio)

Cheap. A 30-clip study is well under $1 on Gemini 2.5 Flash.

## File size limits

| Method | Free | Paid |
|---|---:|---:|
| File API | 2 GB | 20 GB |
| Cloud Storage URI | — | 2 GB/file |
| Inline base64 | 100 MB | 100 MB |

Most computer-use clips are well under 100 MB. Inline upload is fine.

## Access paths — pick one

### Path A: AI Studio (simpler, fastest to get started)

Just a single env var. Generate key at https://aistudio.google.com/apikey.

```bash
export GEMINI_API_KEY=AIza...
```

No GCP project required. Free tier exists but has rate limits. Good for initial exploration.

### Path B: Vertex AI (production, what this study uses)

Uses Application Default Credentials (ADC) via `gcloud`:

```bash
gcloud auth application-default login
# writes ~/.config/gcloud/application_default_credentials.json

export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT
export GOOGLE_CLOUD_LOCATION=global          # or us-central1
export GOOGLE_GENAI_USE_VERTEXAI=true        # tells the SDK to use Vertex
```

ADC file contains refresh tokens; don't commit it. This project's `.envrc.example` expects Path B (the user has a GCP account from other work).

Vertex AI gets preview models (Gemini 3 family) slightly earlier than AI Studio does. For this study that doesn't matter since we're sticking to GA (Gemini 2.5).

## SDK: `google-genai` (the new one)

The `google-genai` Python SDK is the post-March-2025 replacement for the old `google-generativeai`. It handles **both** AI Studio and Vertex AI through the same client object, switching based on the `GOOGLE_GENAI_USE_VERTEXAI` env var. This means the same code runs against both surfaces with no changes — useful if we want to run the study via Vertex and then share a reproducible AI Studio script with the community later.

```python
from google import genai
from google.genai.types import HttpOptions, Part

client = genai.Client(http_options=HttpOptions(api_version="v1"))

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[
        Part.from_uri(
            file_uri="gs://my-bucket/clip.mp4",
            mime_type="video/mp4",
        ),
        "Describe what the user is doing in this video.",
    ],
)
print(response.text)
```

Video can also be passed inline via `Part.from_bytes(video_bytes, mime_type="video/mp4")` if the clip is under 100 MB. Or via the File API for mid-sized files.

## Pricing (resolved per-model)

| Model | Input (text/image/video) | Audio input | Output |
|---|---:|---:|---:|
| **Gemini 2.5 Flash-Lite** | $0.10/1M | $0.30/1M | $0.40/1M |
| **Gemini 2.5 Flash** | $0.30/1M | $1.00/1M | $2.50/1M |
| **Gemini 2.5 Pro** | $1.25/1M ≤200K, $2.50/1M >200K | — | $10/1M ≤200K, $15/1M >200K |
| **Gemini 3 Pro** (discontinued) | $2/1M ≤200K, $4/1M >200K | — | $12/1M ≤200K, $18/1M >200K |
| **Gemini 3.1 Pro** | $2/1M ≤200K, $4/1M >200K | — | $12/1M ≤200K, $18/1M >200K |

**Cost of a 30-clip study** (60s clips, 2k output tokens each, no audio):

| Model | Per-clip input | Per-clip cost | 30-clip cost |
|---|---:|---:|---:|
| 2.5 Flash-Lite | ~17k tok | ~$0.007 | ~$0.21 |
| 2.5 Flash | ~17k tok | ~$0.010 | ~$0.30 |
| 2.5 Pro | ~17k tok | ~$0.040 | ~$1.20 |
| 3.1 Pro | ~6k tok | ~$0.036 | ~$1.10 |

All budgets well under $5. **Not budget-constrained for any Gemini variant.** Study can run all four tiers for ~$3 total.

## Benchmarks on computer-use or screen recording

**None in the fetched docs.** Gemini's published benchmarks are general video understanding (VideoMME, Perception Test, etc.), not computer-use specifically. This is a gap the study fills.

## Known limitations

- **Preview models** (Gemini 3 family) can change behavior without notice
- **Audio+video 45-minute cap** is the hard practical ceiling for a single request
- **File API** has ingest latency for large files — inline is faster for small clips
- **Region availability** may vary — `global` is the safest Vertex AI location for GA models
- **Rate limits** on AI Studio free tier may bottleneck a batch study — Vertex AI has higher limits

## Connections

### Sources
- [Gemini video API docs notes](../sources/gemini-video-api-docs.md) — raw fetch summary for AI Studio + Vertex AI video understanding docs

### Related entities
- [Molmo 2](molmo-2.md) — the open model that claims to beat Gemini 3 Pro on video tracking (discontinued model; see naming resolution above)
- [Gemma 4](gemma-4.md) — Google's own open-weights offering (same org, different position — Gemma 4 is image-first with video bolted on, Gemini is video-native)
- [LiteLLM](litellm.md) — the transport layer used to call Gemini via `vertex_ai/` prefix in the study

### Concepts
- [Video tokenization](../concepts/video-tokenization.md) — Gemini 3 defaults to 70 tokens/frame (4× cheaper than Gemini 2.5's 258); the `media_resolution` dial has only 2 effective states (70 or 280)
- [HF transformers vs vLLM for video](../concepts/hf-vs-vllm-for-video.md) — Gemini is the closed API surface; decoder runs server-side at Google, unlike open models where we control the decoder client-side
- [Structured output for VLM video](../concepts/structured-output-for-vlm-video.md) — **Gemini has the most mature native structured output**: `response_mime_type="application/json"` + `response_json_schema=...`. All variants support it. Docs warn about quality decrease on tuned models but don't quantify.
- [Video-to-action schemas](../concepts/video-to-action-schemas.md) — the unified schema Gemini is prompted to emit via `response_format`
- [LLM-as-judge methodology](../concepts/llm-as-judge.md) — Gemini 2.5 Pro serves as the **judge** for the study's scoring, not just a target model. Self-preference risk flagged; secondary judge mitigation specified.

### Studies
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — tests Gemini 2.5 Flash + Gemini 3.1 Pro against Molmo 2 and Gemma 4

### Runbooks (pending)
- direnv + GCP setup runbook — pending; will cover `gcloud auth application-default login` + `VERTEXAI_PROJECT/LOCATION` env vars

## Open questions for the study

1. **What does "Gemini 3 Pro" in Molmo 2's blog refer to** — Gemini 3.1 Pro (preview on Vertex) or something else? Name resolution needed before claiming anything about head-to-head performance.
2. **Gemini 2.5 Flash vs Gemini 2.5 Pro on computer-use video** — is the quality gap worth 2-4× the latency/cost for our use case?
3. **Does Gemini's audio track processing help or hurt** computer-use video understanding? Most screen recordings have no narration, so maybe neither. But some have keystroke sounds or UI feedback beeps — testable.
4. **Can Gemini parse the exact UI elements** (app name, button label) as reliably as Molmo 2's pointing output does? The output format is text-only vs Molmo 2's coordinate grounding — different parse surfaces for downstream agents.
5. **Vertex AI vs AI Studio for reproducibility** — do they return the same response for the same input and model? They should, but worth a quick check before running the full study.
