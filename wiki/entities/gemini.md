---
title: "Gemini (Google)"
type: entity
tags: [gemini, google, vlm, video, closed, api, vertex-ai, ai-studio]
created: 2026-04-10
updated: 2026-04-10
sources: [gemini-video-api-docs]
---

# Gemini (Google DeepMind)

The closed frontier VLM line from Google DeepMind. Unlike Molmo 2 and Gemma 4 (both open weights), Gemini is **API-only**. For this study, Gemini serves as the **frontier baseline** — the target the open models are chasing. Two access surfaces exist with the same SDK: **Vertex AI** (production, GCP project required) and **AI Studio** (simpler, API key only).

## Models supporting video (as of 2026-04-10)

Per the Vertex AI docs:

| Model | Video | Status | Tokens/frame (default) |
|---|:---:|---|---:|
| **Gemini 3.1 Pro** | ✓ | preview | **70** |
| **Gemini 3 Flash** | ✓ | preview | 70 |
| **Gemini 3.1 Flash-Lite** | ✓ | preview | 70 |
| **Gemini 2.5 Pro** | ✓ | **GA** | 258 |
| **Gemini 2.5 Flash** | ✓ | **GA + preview** | 258 |
| **Gemini 2.5 Flash-Lite** | ✓ | GA + preview | 258 |
| **Gemini 2.0 Flash Live** | ✓ | preview | — |

Gemini 3 tier (3.1 Pro, 3 Flash, 3.1 Flash-Lite) are all in **preview**. Preview APIs can change behavior without notice — a risk if a study takes weeks to run.

Gemini 2.5 tier (Pro, Flash, Flash-Lite) are **GA** and stable. Gemini 2.5 Flash is the default recommendation for a reproducible study.

**Gemini 3 Pro** (not 3.1 Pro) is the variant Molmo 2's blog specifically claims to "beat by a wide margin" on video tracking. This study should test that claim — but Gemini 3 Pro is not in the Vertex AI list above, only Gemini 3.1 Pro. Need to verify whether "Gemini 3 Pro" is Molmo 2's shorthand for "Gemini 3.1 Pro" or refers to an earlier/different variant. **Flagged as a naming ambiguity worth resolving before the study runs.**

## Video constraints

- **Max length with audio**: ~45 minutes
- **Max length without audio**: ~60 minutes (1 hour)
- **Low resolution mode**: up to 3 hours (1M-context models only)
- **Default sampling**: 1 FPS
- **Custom sampling**: via `videoMetadata.fps` parameter
- **Supported formats**: mp4, mpeg, mov, avi, x-flv, mpg, webm, wmv, 3gpp

Gemini supports both the visual and audio streams of a video simultaneously — a unique capability vs Molmo 2 (vision-only) and Gemma 4 26B/31B (also vision-only). For computer-use videos with narrated screen recordings, Gemini can process the narration; the open models cannot without a separate Whisper pass.

## Token cost

| Model tier | Default resolution | Low resolution | Audio |
|---|---:|---:|---:|
| Gemini 3.1 | **70 tokens/frame** | (not specified) | 32 tokens/sec |
| Gemini 2.5 | **258 tokens/frame** | 66 tokens/frame | 32 tokens/sec |

At the default 1 FPS:
- **Gemini 3.1**: ~70 tokens/sec video + 32 tokens/sec audio = ~102 tokens/sec
- **Gemini 2.5**: ~258 tokens/sec video + 32 tokens/sec audio = ~290 tokens/sec

**A 60-second clip**:
- Gemini 3.1: ~6,000 tokens (video+audio)
- Gemini 2.5: ~17,000 tokens (video+audio)

Cheap. A 30-clip study is under a dollar on Gemini 2.5 Flash.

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

## Pricing (not fetched — flagged for later)

The docs link to pricing pages but don't embed numbers. For the study, the relevant unknowns:
- Per-input-token cost for Gemini 2.5 Flash vs 2.5 Pro
- Per-input-token cost for Gemini 3.1 Pro (preview)
- Any free quota on AI Studio that could absorb the whole study

**Rough estimate from prior work**: Gemini 2.5 Flash is ~$0.075 / 1M input tokens. A 30-clip study at ~17k tokens/clip = ~500k tokens = **~$0.04 total input cost**. Negligible.

## Benchmarks on computer-use or screen recording

**None in the fetched docs.** Gemini's published benchmarks are general video understanding (VideoMME, Perception Test, etc.), not computer-use specifically. This is a gap the study fills.

## Known limitations

- **Preview models** (Gemini 3 family) can change behavior without notice
- **Audio+video 45-minute cap** is the hard practical ceiling for a single request
- **File API** has ingest latency for large files — inline is faster for small clips
- **Region availability** may vary — `global` is the safest Vertex AI location for GA models
- **Rate limits** on AI Studio free tier may bottleneck a batch study — Vertex AI has higher limits

## Connections

- [Gemini video API docs notes](../sources/gemini-video-api-docs.md) — raw fetch summary
- [Molmo 2](molmo-2.md) — the open model that claims to beat Gemini 3 Pro on video tracking
- [Gemma 4](gemma-4.md) — Google's own open-weights offering (same org, different position)
- [direnv + GCP setup runbook](../runbooks/direnv-gcp-setup.md) — pending
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — pending

## Open questions for the study

1. **What does "Gemini 3 Pro" in Molmo 2's blog refer to** — Gemini 3.1 Pro (preview on Vertex) or something else? Name resolution needed before claiming anything about head-to-head performance.
2. **Gemini 2.5 Flash vs Gemini 2.5 Pro on computer-use video** — is the quality gap worth 2-4× the latency/cost for our use case?
3. **Does Gemini's audio track processing help or hurt** computer-use video understanding? Most screen recordings have no narration, so maybe neither. But some have keystroke sounds or UI feedback beeps — testable.
4. **Can Gemini parse the exact UI elements** (app name, button label) as reliably as Molmo 2's pointing output does? The output format is text-only vs Molmo 2's coordinate grounding — different parse surfaces for downstream agents.
5. **Vertex AI vs AI Studio for reproducibility** — do they return the same response for the same input and model? They should, but worth a quick check before running the full study.
