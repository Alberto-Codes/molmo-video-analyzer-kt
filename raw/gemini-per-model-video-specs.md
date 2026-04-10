# Gemini per-model video specs

**Source**: Vertex AI model pages + AI Studio docs, fetched 2026-04-10 via research subagent.

## Gemini 2.5 Flash (GA)

- **Context**: 1,048,576 input tokens
- **Max output**: 65,535 tokens
- **Max video length**: ~45 min with audio / ~1 hour without
- **Max videos per prompt**: 10
- **Formats**: mp4, mpeg, mov, avi, x-flv, mpg, webm, wmv, 3gpp
- **Token cost per frame**: **258 default** / **66 low-res** (legacy math)
- **Audio**: processed separately, billed at higher rate
- **Pricing**: Input (text/image/video) $0.30/1M, audio input $1.00/1M, output $2.50/1M
- **Knowledge cutoff**: January 2025
- **Released**: June 17, 2025; discontinuation not before October 16, 2026
- **Preview variant**: `gemini-2.5-flash-preview-09-2025` released September 25, 2025
- **Regions**: Global + US/Canada/SA/Europe/APAC
- **Video benchmarks on model page**: **none**

## Gemini 2.5 Pro (GA)

- **Context**: 1,048,576 input tokens
- **Max output**: 65,535 tokens
- **Max video length**: ~45 min with audio / ~1 hour without
- **Max videos per prompt**: 10
- **Formats**: same as 2.5 Flash
- **Token cost per frame**: **258 default** / **66 low-res** (legacy math)
- **Audio**: Max 8.4 hours / 1M tokens, 1 audio file per prompt max; "summarization, transcription, translation"
- **Pricing** (tiered by input size):
  - Input ≤200K: $1.25/1M
  - Input >200K: $2.50/1M
  - Output ≤200K: $10/1M
  - Output >200K: $15/1M
- **Knowledge cutoff**: January 2025
- **Availability**: GA, global + regional
- **Video benchmark (community)**: VideoMME ~84.8%
- **Video benchmark (model page)**: **none** — spec sheet only

## Gemini 2.5 Flash-Lite (GA)

- **Context**: 1,048,576 input tokens
- **Max output**: 65,535 tokens
- **Max video length**: same as 2.5 Flash
- **Max videos per prompt**: 10
- **Formats**: same set
- **Token cost per frame**: 258/66 (legacy)
- **Pricing**: **Cheapest tier** — Input $0.10/1M, audio input $0.30/1M, output $0.40/1M
- **Knowledge cutoff**: January 2025
- **Released**: July 22, 2025
- **Video benchmarks on model page**: **none**
- **Distinct video capabilities vs 2.5 Flash**: **none** — only price/latency differentiation

## Gemini 3 Pro (Preview — DISCONTINUED 2026-03-26)

⚠️ **This model is no longer available on Vertex AI.** Google directs users to Gemini 3.1 Pro.

- **Context**: 1,048,576 input tokens
- **Max output**: 65,536 tokens
- **Max video length**: ~45 min with audio / ~1 hour without
- **Max videos per prompt**: 10
- **Formats**: same set
- **Token cost per frame**: **70 tokens** (default `MEDIA_RESOLUTION_UNSPECIFIED`)
- **`media_resolution` enum** (Gemini 3 era):
  - `MEDIA_RESOLUTION_HIGH`: 280 tok/frame
  - `MEDIA_RESOLUTION_MEDIUM`: 70 tok/frame
  - `MEDIA_RESOLUTION_LOW`: 70 tok/frame
  - `MEDIA_RESOLUTION_UNSPECIFIED` (default): 70 tok/frame
- **Audio**: explicit deprioritization — *"Gemini 3 Pro models aren't designed around prioritizing supporting audio understanding or image segmentation use cases"*
- **Pricing**:
  - Input ≤200K: $2/1M
  - Input >200K: $4/1M
  - Output ≤200K: $12/1M
  - Output >200K: $18/1M
- **Knowledge cutoff**: January 2025
- **Availability**: Public preview, **discontinued March 26, 2026**
- **Video benchmark**: **Video-MMMU 87.6% (ranked #1 on that benchmark)**
- **Video benchmark (community)**: MMMU-Pro 81.0%
- **Caveat from Google**: *"For information-dense visual content like graphs or charts, the model can sometimes incorrectly extract information or misinterpret the provided resources"*
- **Key note**: This is the **exact variant Molmo 2 tested against**. It no longer exists on the Vertex AI surface. The Molmo 2 "beats Gemini 3 Pro" claim is now **non-reproducible** without Google archival endpoints.

## Gemini 3.1 Pro (Preview — current)

- **Context**: 1,048,576 input tokens
- **Max output**: 65,536 tokens
- **Max video length**: ~45 min with audio / ~1 hour without
- **Max videos per prompt**: 10
- **Formats**: same set
- **Token cost per frame**: 70 default, same `media_resolution` enum as 3 Pro
- **Audio**: softer framing — lists "Audio summarization, transcription, and translation" within video content; less explicit deprioritization than 3 Pro
- **Pricing**: same tier as 3 Pro ($2/$4 input, $12/$18 output)
- **Knowledge cutoff**: January 2025
- **Released**: February 19, 2026
- **Positioning**: "Google's most advanced reasoning Gemini model"; adds `thinking_level=MEDIUM`; ~15% improvement over 3 Pro on reasoning
- **Reasoning benchmark**: ARC-AGI-2 **77.1%** (more than 2× Gemini 3 Pro's ~38%)
- **Video benchmark (community/aggregators)**: **VideoMME 87.2%**
- **Video benchmark (model page)**: **none** — model card is reasoning/coding/agentic focused
- **Distinct video capabilities**: none called out; differentiation vs 3 Pro is reasoning, efficiency, thinking controls — not video

## `media_resolution` cross-reference

| Value | Gemini 3.x | Gemini 2.5 |
|---|---:|---:|
| `HIGH` | 280 | — |
| `MEDIUM` | 70 | — |
| `LOW` | 70 | 66 |
| `UNSPECIFIED` (default) | 70 | 258 |

**Gemini 3 defaults to ~4× cheaper per frame than Gemini 2.5**. This is the single biggest cost reduction in the Gemini 3 era for video.

Note: on Gemini 3, `MEDIUM`/`LOW`/`UNSPECIFIED` all produce 70 tok/frame. **Only `HIGH` gives the 280 tok/frame bump.** The dial has effectively two states (70 vs 280), not three.

## `videoMetadata.fps` parameter

- **Default**: 1 FPS
- **Min/max**: not explicitly specified in fetched docs
- **Guidance**: set low FPS (< 1) for long videos, high FPS for rapid motion / granular temporal analysis

## Multimodal input ordering (all Gemini models)

From the Vertex video-understanding page:
> "If your prompt contains a single video, place the video before the text prompt. If combining text and a single video, place the text prompt **after** the video part."

Consistent with Gemma 4's ordering requirement. Not repeated on individual model pages but applies across all video-capable Gemini models.

## Audio token rate

**32 tokens per second** for the audio track. Independent of video resolution.

## Flags: documented in general docs but NOT per-model

Across the model pages, these are only in the general video-understanding docs:

- Token costs per frame at each `media_resolution` setting
- `videoMetadata.fps` min/max/default
- Video + text ordering
- Audio token rate
- Aggregate "tokens per second of video" math
- **All video benchmarks** — the model pages are spec sheets only. Benchmark numbers come from third-party aggregators (llm-stats, artificialanalysis) or DeepMind model cards (which focus on reasoning, not video)

## Sources

- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-flash
- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-pro
- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-flash-lite
- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-pro
- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-1-pro
- https://ai.google.dev/gemini-api/docs/video-understanding
- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/video-understanding
- https://cloud.google.com/vertex-ai/generative-ai/pricing
- https://deepmind.google/models/model-cards/gemini-3-1-pro/
