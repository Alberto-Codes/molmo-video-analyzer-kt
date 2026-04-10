---
title: "Gemini video understanding API documentation"
type: source
tags: [gemini, google, api, video, vertex-ai, ai-studio, source]
created: 2026-04-10
updated: 2026-04-10
source_type: documentation
authors: [Google]
date: 2026
urls:
  - https://ai.google.dev/gemini-api/docs/video-understanding
  - https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/video-understanding
raw: ../../raw/gemini-video-api-docs.md
---

# Gemini video understanding API docs

**Fetched 2026-04-10**. Two surfaces: AI Studio (simpler, API-key-only) and Vertex AI (production, GCP project + ADC). The `google-genai` SDK handles both through one client object, switching via `GOOGLE_GENAI_USE_VERTEXAI` env var.

## Models supporting video (Vertex AI surface)

| Model | Tier | Status | Tokens/frame default |
|---|---|---|---:|
| Gemini 3.1 Pro | Frontier | preview | 70 |
| Gemini 3 Flash | Frontier | preview | 70 |
| Gemini 3.1 Flash-Lite | Frontier | preview | 70 |
| **Gemini 2.5 Pro** | Production | **GA** | 258 |
| **Gemini 2.5 Flash** | Production | **GA** | 258 |
| Gemini 2.5 Flash-Lite | Production | GA | 258 |
| Gemini 2.0 Flash Live | Legacy | preview | — |

Gemini 2.5 Flash is the default recommendation for reproducible studies (GA, cheap, fast). Gemini 3.1 family is preview — API behavior may change without notice during a multi-week study.

## Video constraints

- Max length with audio: **~45 minutes**
- Max length without audio: **~60 minutes** (1 hour)
- Max at low resolution: **~3 hours** (1M-context models)
- Default sampling: **1 FPS** (overridable via `videoMetadata.fps`)
- Formats: mp4, mpeg, mov, avi, x-flv, mpg, webm, wmv, 3gpp
- Inline upload limit: **100 MB**
- File API upload: up to 20 GB paid / 2 GB free

## Token cost examples

At default 1 FPS sampling:
- **Gemini 3.1**: ~70 tokens/sec video + 32 tokens/sec audio = ~102 tokens/sec
- **Gemini 2.5**: ~258 tokens/sec video + 32 tokens/sec audio = ~290 tokens/sec

**Cost for 60-second clip**:
- 3.1: ~6k tokens → trivial
- 2.5: ~17k tokens → trivial

A 30-clip study is well under $1 on Gemini 2.5 Flash.

## Authentication

### AI Studio (simple)
```bash
export GEMINI_API_KEY=AIza...   # from https://aistudio.google.com/apikey
```

### Vertex AI (production, this project's path)
```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT
export GOOGLE_CLOUD_LOCATION=global
export GOOGLE_GENAI_USE_VERTEXAI=true
```

See `wiki/runbooks/direnv-gcp-setup.md` (pending) for the direnv-wrapped version.

## Canonical Python example (Vertex AI)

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

Alternatives:
- `Part.from_bytes(video_bytes, mime_type="video/mp4")` for inline upload (<100 MB)
- File API (`client.files.upload(...)`) for >100 MB clips

## Gaps in fetched docs

1. **Pricing details**: linked but not included in the fetch. Need to check the pricing page.
2. **Rate limits**: linked but not detailed.
3. **AI Studio video code example**: the fetched page referenced only SDK samples, not a direct AI Studio UI example.
4. **`media_resolution` dial on Gemini 3**: mentioned but not detailed — unclear how to use low/default/high in practice.
5. **Model differentiation for video**: no comparative numbers between 2.5 Flash vs 2.5 Pro vs 3.1 Pro on any video benchmark. The study will have to generate these.
6. **Benchmarks on computer-use or screen-recording**: **none published**.

## Connections

- [Gemini entity page](../entities/gemini.md)
- [direnv + GCP setup runbook](../runbooks/direnv-gcp-setup.md) (pending)
- [Molmo 2 blog](molmo2-blog.md) — claims to beat Gemini 3 Pro on video tracking. **Naming resolved** (see [Gemini entity](../entities/gemini.md)): Gemini 3 Pro was a distinct preview model, discontinued on Vertex AI on 2026-03-26. Gemini 3.1 Pro is the successor.
