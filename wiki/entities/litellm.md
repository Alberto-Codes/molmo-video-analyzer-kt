---
title: "LiteLLM"
type: entity
tags: [litellm, api-client, unified-transport, vertex-ai, vllm, multi-provider]
created: 2026-04-10
updated: 2026-04-10
first_pass_verdict: "works for hosted_vllm/ video targets; BROKEN for vertex_ai/ video targets — silently drops video content"
sources: [litellm-adk-integration]
---

# LiteLLM

**The unified transport layer for this study.** Single `completion()` call surface across Vertex AI Gemini, vLLM-served open models, and 100+ other providers. Real value for a multi-VLM comparison because it eliminates per-provider API adapter code.

> **🛑 KNOWN BUG (2026-04-10): LiteLLM's `vertex_ai/` provider silently drops video content.** Confirmed empirically: sending a `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}` content block to `vertex_ai/gemini-2.5-flash` returns a completion with `prompt_tokens: 17` (text-only budget) and `video_tokens: None` — the video is **not** forwarded to Vertex AI, and no error is raised. The model just sees the text part of the prompt. This is the most dangerous kind of bug: silent data loss with a plausible-looking response. **Do not use LiteLLM for Gemini video targets.** Use `google-genai` direct with `types.Part(inline_data=types.Blob(mime_type="video/mp4", data=video_bytes))` instead — the script `scripts/run_gemini_harness.py` in this repo shows the working pattern. LiteLLM is still fine for `hosted_vllm/` video targets (verified working with `video_url` + `file://` URI — confirmed at 3.4s latency on the first pass). This issue has not been reported upstream as of 2026-04-10; flag for a LiteLLM issue / PR when time allows.

**Docs**: https://docs.litellm.ai/
**PyPI**: https://pypi.org/project/litellm/

## Why we use it

The study needs to call:
- **Gemini 2.5 Flash / 2.5 Pro / 3.1 Pro** via Vertex AI
- **Molmo 2** via vLLM-served OpenAI-compat server
- **Gemma 4** via vLLM-served OpenAI-compat server (or HF transformers direct)

Without LiteLLM, each target needs its own client code: `google-genai` for Vertex, `openai` SDK pointed at vLLM's endpoint, maybe raw `requests` for edge cases. With LiteLLM, it's one `litellm.completion()` call and the provider-specific routing happens via a prefix on the model string.

## Provider prefixes we care about

| Target | Model string | Auth |
|---|---|---|
| Gemini 2.5 Flash | `vertex_ai/gemini-2.5-flash` | ADC (`gcloud auth application-default login`) |
| Gemini 2.5 Pro | `vertex_ai/gemini-2.5-pro` | same |
| Gemini 3.1 Pro | `vertex_ai/gemini-3-1-pro` | same |
| Molmo 2-8B | `hosted_vllm/allenai/Molmo2-8B` | `api_base=http://vllm:8000/v1`, `api_key="EMPTY"` |
| Gemma 4 26B A4B | `hosted_vllm/google/gemma-4-26B-A4B-it` | same vLLM server |
| Gemma 4 31B | `hosted_vllm/google/gemma-4-31B-it` | same |

**Critical**: LiteLLM's `vertex_ai/` provider is its **own native Vertex wrapper**. It does **not** honor the `GOOGLE_GENAI_USE_VERTEXAI=true` env var (that's a `google-genai` SDK flag). For LiteLLM, the `vertex_ai/` prefix IS the switch. Different mechanism, same auth (ADC), same destination.

## Auth setup

### For Vertex AI (our path)

```bash
# One-time
gcloud auth application-default login

# In .envrc
export VERTEXAI_PROJECT=your-gcp-project
export VERTEXAI_LOCATION=us-central1
```

LiteLLM picks up ADC automatically. No service-account JSON needed for dev; in CI/CD use a service account and set `GOOGLE_APPLICATION_CREDENTIALS`.

### For vLLM-served open models

```bash
# If the vLLM server is on localhost
export HOSTED_VLLM_API_BASE=http://localhost:8000/v1
export HOSTED_VLLM_API_KEY=EMPTY

# Or pass per-call as api_base / api_key kwargs
```

## Video input handling

### Gemini via Vertex — documented, works

Unified `"type": "file"` content block with `file_id` URIs. Supported schemes: `gs://`, `https://`, `data:video/mp4;base64,...`.

```python
from litellm import completion

response = completion(
    model="vertex_ai/gemini-2.5-flash",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the user's actions in this screen recording."},
            {"type": "file", "file": {
                "file_id": "gs://my-bucket/clip.mp4",
                "format": "video/mp4"
            }},
        ],
    }],
)
print(response.choices[0].message.content)
```

LiteLLM translates the unified `file` block into Vertex's native `fileData` / `inline_data` Part format under the hood. Equivalent to calling `google-genai` with `Part.from_uri(...)`.

### vLLM via LiteLLM — partial, with a workaround

vLLM's OpenAI-compat server accepts `{"type": "video_url", "video_url": {"url": "..."}}` for models whose registry entry declares video support.

**The Molmo 2 problem**: Molmo 2's vLLM registry entry is `T + I+ / V` — meaning it supports text+multi-image OR text+video, but NOT mixed image+video in the same request. The video path goes through a different code branch than the image path.

**The practical workaround for both Molmo 2 and Gemma 4**: **pre-decode video to frames client-side** and send as a sequence of `image_url` blocks:

```python
# Decoder lives in our code, not inside LiteLLM or vLLM
frames_base64 = decode_with_torchcodec(video_path, num_frames=32)

messages = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe the user's actions."},
        *[{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f}"}}
          for f in frames_base64]
    ]
}]

response = completion(
    model="hosted_vllm/allenai/Molmo2-8B",
    messages=messages,
    api_base="http://localhost:8000/v1",
    api_key="EMPTY",
)
```

**This is where the decoder-backend choice lives**: we control decoding in our Python code before LiteLLM is called. Using torchcodec here eliminates cv2's VFR fragility. See [HF vs vLLM for video concept](../concepts/hf-vs-vllm-for-video.md) for the full decoder discussion.

## Content-shape asymmetry (unavoidable)

LiteLLM unifies **transport** but not **content shape**. The study still needs a small helper that builds the right content block per family:

```python
def build_video_content(family, clip_path, prompt_text):
    if family == "gemini_vertex":
        return [
            {"type": "text", "text": prompt_text},
            {"type": "file", "file": {
                "file_id": upload_to_gcs(clip_path),
                "format": "video/mp4"
            }},
        ]
    elif family in ("molmo2_vllm", "gemma4_vllm"):
        frames = decode_with_torchcodec(clip_path, num_frames=32)
        return [
            {"type": "text", "text": prompt_text},
            *[{"type": "image_url", "image_url": {"url": frame_to_data_uri(f)}}
              for f in frames],
        ]
```

~20 lines of helper, not a heavy adapter. LiteLLM handles the actual API call in both branches via the same `completion()` function.

## Decoder-backend asymmetry (also unavoidable)

- **Gemini via Vertex**: Google decodes server-side from the `gs://` URI. We don't control the decoder.
- **vLLM open models**: we pre-decode client-side with torchcodec.

These decoders may produce slightly different frame content on VFR computer-use video. **Document this in the study limitations section.** Can't eliminate the asymmetry because Google doesn't expose a "here are the frames I actually used" response field.

## Known gotchas

- **`vertex_ai/` prefix does NOT honor `GOOGLE_GENAI_USE_VERTEXAI=true`** — if you see this env var in existing code from `../molmo-video-analyzer`, it's for the `google-genai` SDK, not LiteLLM
- **`hosted_vllm/` is a thin OpenAI-compat pass-through** — if vLLM's server rejects a content block, LiteLLM will return the vLLM error unchanged
- **No caching across calls** — each clip runs fresh, no prefix sharing. Fine for an evaluation study; could matter for production serving
- **Rate limits are provider-specific** — LiteLLM doesn't abstract away Vertex AI's quotas or vLLM's max-concurrent-requests

## Connections

### Related entities
- [Gemini](gemini.md) — models we call via the `vertex_ai/` prefix (2.5 Flash, 2.5 Pro, 3.1 Pro)
- [Molmo 2](molmo-2.md) — uses `hosted_vllm/` prefix, needs frame-pre-decode workaround because vLLM's Molmo 2 registry entry is `T + I+ / V` (mixed image+video in one request not supported)
- [Gemma 4](gemma-4.md) — uses `hosted_vllm/` prefix, same frame-pre-decode workaround (vLLM's Gemma 4 video path is in code but not in the supported-models docs table)
- [Google ADK](google-adk.md) — composes LiteLLM via `google.adk.models.lite_llm.LiteLlm` wrapper (with a known file_uri passthrough bug we work around)

### Concepts
- [HF vs vLLM for video](../concepts/hf-vs-vllm-for-video.md) — decoder-backend discussion; torchcodec pre-decode feeds into LiteLLM's `image_url` content blocks
- [Video tokenization](../concepts/video-tokenization.md) — frame budgets that flow through LiteLLM unchanged
- [Structured output for VLM video](../concepts/structured-output-for-vlm-video.md) — `response_format` mechanics via LiteLLM across Vertex AI and `hosted_vllm/` surfaces. **LiteLLM is the unified entry point for schema enforcement** in the study.
- [Video-to-action schemas](../concepts/video-to-action-schemas.md) — the unified Pydantic schema passed as `response_format=VideoAnalysis` via LiteLLM to all three model families
- [LLM-as-judge methodology](../concepts/llm-as-judge.md) — LiteLLM also fronts the judge model (Gemini 2.5 Pro) with its own structured output schema for per-axis scoring

### Studies
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — where this all runs

### Sources
- [litellm-adk-integration raw notes](../../raw/litellm-adk-integration.md) — full provider+auth+video extraction

## Open questions

1. **Does LiteLLM's `file` block work with `https://` URIs**, or only `gs://` and base64-inline? Matters for whether we need GCS upload in the loop or can point at public clip hosts.
2. **What's the exact rate limit behavior** when we hammer the vLLM-served endpoint with 20 clips × 4 models × (32 frames each) through LiteLLM? Any retry logic needed?
3. **Does LiteLLM's response format normalize token counts** across Vertex and vLLM? Matters for cost reporting in the study.
