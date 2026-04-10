---
title: "Video tokenization across VLMs"
type: concept
tags: [video, tokenization, frame-budget, sampling-rate, molmo2, gemma-4, gemini]
created: 2026-04-10
updated: 2026-04-10
sources: [molmo2-paper, gemma4-hf-cards, gemini-video-api-docs]
---

# Video tokenization across VLMs

**How each VLM converts a video into tokens, and why the defaults differ across Molmo 2, Gemma 4, and Gemini.**

The three model families all advertise "native video input" but implement it very differently. Fair comparison requires understanding these differences so you can either match them or explicitly flag where you didn't.

## Cross-model summary

| Model | Default FPS | Max frames | Tokens/frame | Max vision tokens | Max clip length |
|---|---:|---:|---:|---:|---:|
| **Molmo 2 (all variants)** | **2 FPS** | 128 / 384 | **81** | 10,368 / 31,104 | ~192s (standard) |
| **Gemma 4 (all variants)** | **1 FPS** | **32 hard cap** | **70-280** (dial) | ~2,500 (at 70) | **60s hard cap** |
| **Gemini 2.5 (all)** | 1 FPS | — | **258** default | bounded by context | ~45 min (with audio) |
| **Gemini 3.1 Pro / 3 Flash** | 1 FPS | — | **70** default | bounded by context | ~45 min (with audio) |

**Immediate observation**: at defaults, Molmo 2 runs at **double** the temporal resolution of everything else. Running each model at its default is NOT an apples-to-apples comparison — Molmo 2 gets twice as much information per second of video.

## Molmo 2 (from arXiv:2601.10611)

- **Sampling**: 2 FPS default (paper calls it `S = 2`)
- **Max frames**: 128 standard, 384 long-context
- **Tokens per frame**: ~81
  - Derivation: SigLIP 2 So400m/14 at 384×384 → 27×27 = 729 patches per frame → 3×3 attentional pooling → 81 pooled vision tokens
- **Total vision budget**: 128 × 81 = 10,368 (standard); 384 × 81 = 31,104 (long-context)
- **Max sequence length**: 36,864 (4B/8B), 65,536 (O-7B)
- **Video tiling**: **single crop per frame** (no tiling for video; images get up to 24 crops at inference)
- **Temporal mixing**: none in the vision tower. Per-frame independent encoding; temporal reasoning happens in the LLM via bidirectional vision-token attention (PrefixLM)

**Implication**: at 384×384 per frame with no tiling, Molmo 2 will **lose small UI text** on HD screen captures. A 1920×1080 screen is ~5× larger linearly; downsampling to 384² destroys most ~12pt font detail.

## Gemma 4 (all variants)

- **Sampling**: 1 FPS default
- **Max frames**: **32 hard cap** (`_VIDEO_MAX_FRAMES = 32` in `gemma4_mm.py`)
- **Max clip length**: **60 seconds hard cap** at 1 FPS → 60 frames, but capped at 32
- **Tokens per frame**: configurable via vision token budget dial
  - 70 ("soft tokens", the default for video) + 2 boi/eoi + ~6 timestamp tokens ≈ **78-84 tokens/frame effective**
  - Other budget values (140, 280, 560, 1120) are for image input, not typically used for video
- **Max vision budget**: 32 × ~78 ≈ **2,500 tokens** total for a max video
- **Video tiling**: frames are downscaled uniformly; no tiling
- **Vision encoder differs by variant**:
  - E2B/E4B: ~150M params (smaller)
  - 26B MoE / 31B dense: ~550M params (3.7× larger)
  - **Critical**: vision quality is NOT uniform across the Gemma 4 family. The E-series has a qualitatively weaker vision tower.

**Implication**: Gemma 4 is the **most frame-limited** of the three — only 32 frames max, hard-capped at 60 seconds. Computer-use clips longer than 60s must be segmented. At 70 tokens/frame, it's also the cheapest to run per clip.

**Framing caveat**: Gemma 4 is an **image model with frame sequences bolted on**, not a video-native architecture. Temporal understanding is limited to what 32 independently-processed frames can convey via the LLM's attention. No temporal conv, no optical flow, nothing native to motion.

## Gemini 2.5 (all variants)

- **Sampling**: 1 FPS default (overridable via `videoMetadata.fps`)
- **Max clip length**: ~45 min with audio / ~60 min without (1M-context models)
- **Tokens per frame**:
  - `MEDIA_RESOLUTION_UNSPECIFIED` (default): **258**
  - `MEDIA_RESOLUTION_LOW`: 66
- **Audio**: +32 tokens/sec, processed as a separate stream

At 1 FPS default, a 60-second clip costs ~17k tokens (video + audio). A full 45-minute clip with audio costs ~800k tokens.

## Gemini 3.x (3 Pro discontinued, 3.1 Pro current)

- **Sampling**: 1 FPS default
- **Max clip length**: same as 2.5 (~45 min with audio / ~60 min without)
- **Tokens per frame**:
  - `MEDIA_RESOLUTION_UNSPECIFIED` (default): **70** — a **~4× reduction** vs 2.5
  - `MEDIA_RESOLUTION_HIGH`: 280 (the only way to get more tokens on Gemini 3)
  - `MEDIUM` / `LOW` / `UNSPECIFIED`: all give 70
- **The dial effectively has two states on Gemini 3**: 70 or 280

At 70 tokens/frame, a 60-second clip is ~6k tokens (video + audio) — making Gemini 3 Pro roughly as cheap per clip as Gemma 4 despite being a frontier closed model.

## Why the defaults differ

1. **Molmo 2 is video-native**. Higher FPS (2 vs 1) reflects the paper's focus on video tracking benchmarks where temporal motion matters. The 128-frame cap is generous.
2. **Gemma 4 is image-first**. The 32-frame / 60-second cap suggests Google didn't prioritize long video for this release. Video is treated as "a batch of downscaled images with timestamps".
3. **Gemini targets production breadth**. 45-60 minute clips accommodate meetings, lectures, tutorials. The low per-frame token budget on Gemini 3 is explicitly about making long video economic.

## Apples-to-apples strategies for the study

Three options, each with tradeoffs:

**Option A: Match all models to 1 FPS, 60-second clips.** This pins Gemma 4 at its maximum (60s × 1 FPS = 60 frames, clipped to 32), pins Gemini at its comfortable default, and forces Molmo 2 below its default. Risk: Molmo 2 may underperform because it's used to 2 FPS during training.

**Option B: Run each model at its default and report the asymmetry.** More honest about the architectural differences. The study explicitly documents that each model is running at the FPS/frame count its designers intended. Con: comparisons involve different amounts of data per clip.

**Option C: Use 10-second clips at 2 FPS across all models.** 20 frames each, well within Gemma 4's 32-frame cap. All models get identical temporal coverage. Con: 10 seconds may be too short to capture meaningful computer-use tasks.

**Recommendation for the first study pass**: **Option C with ~15-30 second clips at 1 FPS** (15-30 frames). Fits Gemma 4's cap, is non-trivially below Molmo 2's max, and gives all three models comparable frame count. The Molmo 2 disadvantage from running below its default 2 FPS can be acknowledged and tested in a follow-up.

## Connections

- [Molmo 2 entity](../entities/molmo-2.md) — full vision encoder detail for 81-tok/frame derivation
- [Gemma 4 entity](../entities/gemma-4.md) — variant-specific vision tower sizes
- [Gemini entity](../entities/gemini.md) — per-model dial details and `media_resolution` enum
- [Molmo 2 paper source](../sources/molmo2-paper.md) — arXiv:2601.10611 extraction
- [HF transformers vs vLLM for video](hf-vs-vllm-for-video.md) — how the decoder backend affects which frames you actually see
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — methodology draft pins all models at 1 FPS × 32 frames max; the study page references this concept to justify the choice

## Open questions

1. **Does running Molmo 2 at 1 FPS (below its default 2 FPS) meaningfully hurt quality**, or is the extra temporal resolution only useful for fast motion (which computer-use video doesn't have)?
2. **Does Gemma 4 do better at higher token-per-frame budgets** for UI element recognition, even at the cost of fewer frames? We should test 70 vs 280 if budget allows.
3. **Is Gemini 3.1 Pro's 70 tokens/frame actually enough** for reading small UI text, or do we need `MEDIA_RESOLUTION_HIGH` at 280 tokens/frame?
4. **Does any of the three models support a "just show me the frames it actually used" output** for post-hoc verification that our frame budget is being respected?
