---
title: "Molmo 2 paper (arXiv:2601.10611)"
type: source
tags: [molmo2, ai2, paper, arxiv, video-tracking, gemini-comparison]
created: 2026-04-10
updated: 2026-04-10
source_type: paper
authors: [Clark, Zhang, Ma, Park, et al. (Ai2)]
date: 2025-12
url: https://arxiv.org/abs/2601.10611
raw: ../../raw/molmo2-paper-arxiv-2601-10611.md
---

# Molmo 2 paper (arXiv:2601.10611)

**Clark, Zhang, Ma, Park, et al. "Molmo2: Open Weights and Data for Vision-Language Models with Video Understanding and Grounding." Ai2, December 2025.**

Full extraction notes in [raw/molmo2-paper-arxiv-2601-10611.md](../../raw/molmo2-paper-arxiv-2601-10611.md). Canonical references: [arXiv](https://arxiv.org/abs/2601.10611) · [HF paper page](https://huggingface.co/papers/2601.10611) · [GitHub](https://github.com/allenai/molmo2) · [blog](https://allenai.org/blog/molmo2) · [tech report PDF](https://www.datocms-assets.com/64837/1766008501-molmo2-tech-report.pdf).

## Headline: Molmo 2-8B vs Gemini 3 Pro on video tracking

| Benchmark | Molmo2-8B J&F | Gemini 3 Pro J&F | Delta |
|---|---:|---:|---:|
| MeViS (valid) | 62.3 | 42.5 | +19.8 |
| MeViS (valid-u) | 70.8 | 51.1 | +19.7 |
| Ref-YT-VOS (valid) | 70.2 | 55.0 | +15.2 |
| Ref-DAVIS (valid) | 72.7 | 66.6 | +6.1 |
| ReasonVOS (valid) | 65.8 | 52.6 | +13.2 |
| **Molmo2-Track overall** | **56.2** | **44.6** | +11.6 |

**Video pointing**: 38.4 vs 20.0 F1 for Molmo 2-8B vs Gemini 3 Pro.

The "beats Gemini 3 Pro by a wide margin" headline refers to MeViS and Molmo2-Track. Ref-DAVIS is a narrower win. **All five benchmarks are natural-scene referring object segmentation — zero computer-use video in the paper's evaluation.**

## Critical methodology flags

1. **Paper tested against Gemini 3 Pro, NOT 3.1 Pro.** Gemini 3 Pro was **discontinued on Vertex AI on 2026-03-26**. The Molmo 2 claim is now **non-reproducible** without Google archival endpoints. See [Gemini entity](../entities/gemini.md) for the full Gemini-naming resolution.

2. **All video benchmarks are natural-scene referring object segmentation.** No GUI, no screen recordings, no software workflows. Any Molmo 2 claim on computer-use video is extrapolation beyond the paper's evidence. **This is the single most important caveat for our comparison study.**

3. **Evaluation protocol uses SAM 2** as a conversion layer: Molmo 2 outputs point tracks, SAM 2 converts points to segmentation masks, and J&F is computed against mask ground truth. So Molmo 2 is not directly evaluated on mask output — it's a pipeline.

## Token cost and frame budget (now resolved)

- **Sampling rate**: **2 FPS** (double the 1 FPS Gemini/Gemma default — keep in mind for fair comparison)
- **Max frames**: 128 standard, 384 long-context
- **Tokens per frame**: **~81** (729 SigLIP patches pooled via 3×3 attentional pooling)
- **Total vision budget**: 128×81 = 10,368; 384×81 = 31,104
- **Max sequence length**: 36,864 (4B/8B), 65,536 (O-7B)

These close the "undisclosed frame cost" gap that was present from the HF card alone.

## Vision encoder (beyond "SigLIP 2")

- SigLIP 2 So400m/14 at 384×384, 380M params, 27 layers, 1152 hidden
- Feature concat from layers 25 + 19 (inherited from Molmo 1)
- Per-frame independent encoding, NO temporal conv or cross-frame ViT attention
- Temporal mixing happens only in LLM via bidirectional attention over vision tokens (PrefixLM)
- Pooling: 2×2 windows for images, 3×3 for video (shared params)
- Image tiling: up to 24 crops at inference; **video uses single crop per frame** — further resolution loss for video vs image input
- SwiGLU MLP projection
- **Requires SDPA, not FlashAttention-2** (the bidirectional vision attention breaks FA-2)

## Training data mixture (SFT)

- 18.2% video QA + 13.6% video pointing + 13.6% video tracking = **45.4% video**
- 22.7% image QA + 9.1% image pointing = 31.8% image
- Rest: captions + NLP
- **8.9M examples across 104 datasets**
- New datasets: Molmo2-VideoPoint (650k instances from 280k natural videos), Molmo2-VideoTrack (15k queries over 3.6k clips), Molmo2-Cap (431k clip-level captions)
- **All training video is natural-scene. None is UI/GUI/screen-capture.**

## Implicit domain mismatches for computer-use

1. SigLIP 2 trained primarily on natural images → small fonts / cursors / menu state transitions OOD
2. **384×384 encoder resolution** destroys text legibility on HD screen captures (~5× linear / ~25× pixel downscale from 1920×1080)
3. Pointing output uses 0-1000 normalized coordinates — fine as a coordinate system, but precise UI-element localization is unvalidated
4. Single-crop per video frame vs up to 24 crops for image input — further resolution loss for video

## SlowFast inference (Appendix E)

Query-driven frame selection: 50% global + 50% local top-scoring frames. Matches 224-frame accuracy with ~43% fewer vision tokens. Falls back to periodic sampling at FPS ≥ 2.

**Potentially useful for long computer-use clips** — most screen recording frames are idle. SlowFast concentrates on frames that change.

## Connections

- [Molmo 2 entity](../entities/molmo-2.md) — family overview, hardware targets, study framing
- [Molmo 2 HF cards source](molmo2-hf-card.md) — complementary card details
- [Molmo 2 blog source](molmo2-blog.md) — release announcement with the marketing framing
- [Gemini entity](../entities/gemini.md) — the models the paper compares against, including the discontinued Gemini 3 Pro
- [Video tokenization concept](../concepts/video-tokenization.md) — cross-model comparison of frame budgets
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — methodology draft testing Molmo 2-8B against current Gemini frontier on computer-use video (the paper's Gemini 3 Pro target is discontinued, so the study pivots to Gemini 3.1 Pro + 2.5 Flash)

## Open questions this source closes

- ✅ Token cost per frame (was undisclosed on HF card) → **81 tokens/frame**
- ✅ Max frames per request → **128 or 384 depending on long-context flag**
- ✅ Default sampling rate → **2 FPS** (previously unknown, differs from Gemini/Gemma defaults)
- ✅ Vision encoder detail beyond "SigLIP 2" → **full spec above**
- ✅ Gemini variant tested → **Gemini 3 Pro, now discontinued**
- ✅ Computer-use coverage → **none — the study fills a real gap**

## Open questions this source leaves

- What are the **exact numerical Image QA scores** that support "8B lands just behind GPT-5 / GPT-5 mini"? Paper has charts; exact table not extracted.
- Can Molmo 2's output format be **parsed reliably** for structured UI element extraction in a downstream agent loop? The coordinate system is clean; the question is whether the model produces coordinates for UI elements specifically or only for natural objects.
- What's the actual inference throughput and cost comparison between Molmo 2-8B and the Gemini variants tested? Paper doesn't publish latency.
