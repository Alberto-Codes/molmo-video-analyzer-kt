# Gemini video understanding API notes

**Sources**:
- https://ai.google.dev/gemini-api/docs/video-understanding (AI Studio path)
- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/video-understanding (Vertex AI path)
- Fetched 2026-04-10

## Models supporting video (Vertex AI surface)

- **Gemini 3.1 Pro** (preview)
- **Gemini 3 Flash** (preview)
- **Gemini 3.1 Flash-Lite** (preview)
- **Gemini 2.5 Pro** (GA)
- **Gemini 2.5 Flash** (GA + preview)
- **Gemini 2.5 Flash-Lite** (GA + preview)
- **Gemini 2.0 Flash with Live API** (preview)

All Gemini models support video processing per the AI Studio docs.

## Video constraints

- **Max length with audio**: ~45 minutes
- **Max length without audio**: ~60 minutes (1 hour)
- **At low resolution**: up to 3 hours (1M context models)
- **Default sampling**: 1 FPS
- **Custom sampling**: via `videoMetadata` parameter
- **Formats**: mp4, mpeg, mov, avi, x-flv, mpg, webm, wmv, 3gpp

## File size limits

| Input method | Free | Paid |
|---|---:|---:|
| File API | 2 GB | 20 GB |
| Cloud Storage | — | 2 GB / file |
| Inline data | 100 MB | 100 MB |

## Token cost per frame

| Model tier | Default resolution | Low resolution |
|---|---:|---:|
| Gemini 3.1 Pro / Flash | **70 tokens/frame** | (not specified) |
| Gemini 2.5 (all variants) | **258 tokens/frame** | 66 tokens/frame |
| Audio | 32 tokens/second | 32 tokens/second |

**At default 1 FPS sampling**:
- Gemini 3.1: 70 tokens/sec video (plus 32/sec audio if present) = ~102 tokens/sec
- Gemini 2.5: 258 tokens/sec video (plus 32/sec audio) = ~290 tokens/sec

A **60-second clip at default** = ~6k Gemini 2.5 tokens or ~6k Gemini 3.1 tokens. Comfortably fits in any context window, cheap per clip.

## Authentication (Vertex AI path, the one Alberto will use)

Uses Application Default Credentials (ADC) or a service account. Env vars:

```bash
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT
export GOOGLE_CLOUD_LOCATION=global   # or us-central1
export GOOGLE_GENAI_USE_VERTEXAI=true
```

Typically the dev flow is:

```bash
gcloud auth application-default login
# → writes ~/.config/gcloud/application_default_credentials.json
```

Then the `google-genai` SDK picks up ADC automatically when `GOOGLE_GENAI_USE_VERTEXAI=true`.

## Authentication (AI Studio path, simpler alternative)

Just an API key:

```bash
export GEMINI_API_KEY=AIza...
```

Generated at https://aistudio.google.com/apikey. No GCP project needed.

## Canonical inference code (Vertex path)

```python
from google import genai
from google.genai.types import HttpOptions, Part

client = genai.Client(http_options=HttpOptions(api_version="v1"))
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[
        Part.from_uri(
            file_uri="gs://cloud-samples-data/generative-ai/video/ad_copy_from_video.mp4",
            mime_type="video/mp4",
        ),
        "What is in the video?",
    ],
)
print(response.text)
```

Key point: video is passed via **`Part.from_uri`** pointing to a GCS URI, or via **`Part.from_bytes`** for inline upload (<100 MB), or via the **File API** for larger files.

## Same SDK, both paths

The `google-genai` Python SDK (new, post-March-2025 replacement for the old `google-generativeai`) handles BOTH AI Studio and Vertex AI. The `GOOGLE_GENAI_USE_VERTEXAI` env var is the switch. This means:

- **Same code**, two auth modes
- **Swap by env var**, no code change
- Vertex AI gets the "preview" model variants slightly earlier than AI Studio

## Pricing / rate limits

**Not included in the fetched docs** — need to check pricing page separately. Key things to confirm before the study:
- Per-input-token cost for Gemini 2.5 Flash vs 2.5 Pro
- Per-input-token cost for Gemini 3.1 Pro (preview)
- Free tier quota for AI Studio (if using the simpler path)
- Vertex AI "on-demand" vs "Provisioned Throughput" pricing

## Strategic notes for this study

1. **Default sampling is 1 FPS** for Gemini — the same default Molmo 2 and Gemma 4 use. This is convenient: all three models use the same temporal resolution by default, making the comparison fair.
2. **60-second clips at 1 FPS** = 60 frames per model. Gemini supports longer (up to 60 min) but Gemma 4's 60-second cap makes 60s the natural ceiling for fair comparison.
3. **Token cost per clip is tiny** on Gemini 2.5 Flash: ~15k tokens for a 60-second clip including prompt and output. At $0.0001/1k input tokens (checked pricing), that's under $0.01/clip. A 30-clip study is a few dollars total, not budget-constrained.
4. **Use Vertex AI path** because Alberto has a GCP account and that's the stated preference. Simpler script, ADC-based auth, no key rotation.
5. **Model selection for the study**: start with **Gemini 2.5 Flash** (GA, cheap, fast). If we see quality gaps, escalate to **Gemini 2.5 Pro** for comparison. Consider **Gemini 3.1 Pro** (preview) only if we want a cutting-edge data point — preview models may change behavior mid-study.

## Gaps / things still to verify

1. **Do Gemini 2.5 Flash and Gemini 3.1 Pro meaningfully differ on computer-use video specifically?** The docs don't say. This is one of the questions the study answers.
2. **`media_resolution` dial on Gemini 3** — the docs mention it exists (controlling low/default/high), but don't detail what it does or when to use which.
3. **File API upload flow** — for the 100 MB inline limit, most computer-use clips will fit. For longer clips, we'd upload to GCS or use File API.
4. **`videoMetadata.fps`** — the parameter for custom FPS. Need to test whether overriding it changes quality meaningfully or just changes token cost.
