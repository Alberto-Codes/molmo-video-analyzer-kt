---
title: "SigLIP 2"
type: entity
tags: [siglip2, vision-encoder, google-deepmind, vlm, molmo2, webli, loca]
created: 2026-04-10
updated: 2026-04-10
sources: [siglip2-research]
---

# SigLIP 2

Google DeepMind's multilingual vision-language encoder, released February 2025. The vision tower behind Molmo 2 (So400m/14 variant at 384×384), PaliGemma 2, and likely other Gemma-family multimodal models. **Relevant to this wiki because the study's "small UI text unreadable" caveat depends on SigLIP 2's specific design choices** — and those choices turn out to be less limiting than we originally framed them.

**Paper**: [arXiv:2502.14786](https://arxiv.org/abs/2502.14786) — Tschannen, Kumar, Mustafa, et al. "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features." Google DeepMind, Feb 2025.

## The Molmo 2 variant

Molmo 2 uses **`siglip2-so400m-patch14-384`**. The naming decodes to:
- **So400m** — Shape-Optimized ~400M-parameter ViT (Alabdulmohsin et al 2023), width/depth chosen via compute-optimal shape search. Sits between ViT-L (303M) and ViT-g (1B).
- **/14** — 14-pixel patch size
- **384** — 384×384 input resolution

| Spec | Value |
|---|---|
| Parameters | ~400M |
| Input resolution | 384×384 |
| Patch size | 14×14 |
| Patches per image | **27×27 = 729 tokens** |
| Hidden dim | 1152 |
| Layers | 27 |
| MHA heads | 16 |
| MLP dim | 4304 |
| Vocabulary | 256k (Gemma tokenizer) |
| Text encoder context | 64 tokens |

Molmo 2 applies a 3×3 attentional pool to the 729 patches per video frame, yielding ~81 vision tokens per frame (see [Molmo 2 entity](molmo-2.md) for the derivation).

## Variants available (Molmo 2 could have chosen)

SigLIP 2 ships a broad grid, not just one size:

| Size | Params | Fixed resolutions (patch) | NaFlex |
|---|---:|---|:---:|
| Base (B) | 86M | 224, 256, 384, 512 (p16); 256 (p32) | ✓ |
| Large (L) | 303M | 256, 384, 512 (p16) | — |
| **So400m** | **~400M** | **224, 384 (p14); 256, 384, 512 (p16)** | **✓** |
| Giant-opt (g) | ~1B | 256, 384 (p16) | — |

**Alternatives Molmo 2 could have chosen but didn't**:

- **`siglip2-so400m-patch16-512`** — same model size, **higher resolution** (32×32 = 1,024 patches per image instead of 729). Would have given Molmo 2 roughly 40% more vision tokens per frame at the cost of larger context usage.
- **`siglip2-so400m-patch16-naflex`** — the **NaFlex variant**, explicitly pitched in the HF blog as *"useful for OCR tasks (minimal aspect ratio distortion) and document understanding (appropriate resolution handling)"*. Designed for exactly the content class (UI, documents, screen captures) that computer-use video is.

**No Molmo 2 paper passage justifies 384² over these alternatives.** The choice appears driven by drop-in backward compatibility with the Molmo 1 recipe (Molmo 1 used SigLIP 1 So400m/14 384, same pool sizes, same connector architecture), not by a principled analysis of resolution tradeoffs.

**For the study**: worth flagging that Molmo 2 is potentially leaving resolution on the table for UI content. A follow-up could test whether a Molmo 2 variant with the 512² or NaFlex encoder performs materially better on computer-use video.

## Training objective (four losses combined)

1. **Sigmoid contrastive loss** (inherited from SigLIP 1) — per-pair sigmoid, no global softmax normalization. Enables batch-size-independent training.
2. **LocCa decoder / captioning loss** — parallel text decoder trained on:
   - Holistic captioning
   - Bounding-box prediction from region captions
   - Region caption prediction from bboxes
3. **Self-distillation** (added only in final 20% of training): global-local loss + masked prediction loss (50% patch masking) with EMA teacher
4. **Online data curation** — ACID-style hard-example mining

**Differences from SigLIP 1**: SigLIP 1 was sigmoid contrastive only. SigLIP 2 adds LocCa, self-distillation, masked prediction, more multilingual data, NaFlex variants, and the larger Gemma-tokenizer text tower.

**LocCa is the most important addition** for computer-use content — the decoder's captioning objective implicitly teaches the encoder to read embedded text in web images. This gives SigLIP 2 some OCR capability as a side effect. It's not trained on UI specifically, but it has seen a lot of web screenshots with embedded text.

## Training data

**WebLI** — Google's proprietary multilingual web image-text corpus. Same corpus as SigLIP 1 and PaliGemma.

Per the paper: **"90% of the training image-text pairs is sourced from English web pages, and the remaining 10% from non-English web pages"**.

**No OCR-specific, document, UI, or screen-capture augmentation is disclosed in the paper.**

**For the study**: SigLIP 2 was trained on natural web imagery, not on UI-specific content. Our test input (computer-use screen recordings) is an **out-of-distribution domain**, even if SigLIP 2's LocCa objective gives it some incidental OCR capability.

## Benchmarks relevant to text-dense content

From the SigLIP 2 paper (PaliGemma evaluation protocol, So400m/384):

| Benchmark | SigLIP 1 | **SigLIP 2** | Delta |
|---|---:|---:|---:|
| TextVQA | 69.7 | **74.0** | +4.3 |
| DocVQA | 62.7 | **65.9** | +3.2 |
| InfoVQA | 34.7 | **37.1** | +2.4 |
| OCR-VQA | 74.4 | **75.2** | +0.8 |
| TextCaps (CIDEr) | 145.0 | **150.9** | +5.9 |
| RefCOCO (L/256) | 67.33 | **86.04** | +18.7 |

**Interpretation**:
- SigLIP 2 is measurably better than SigLIP 1 on text-heavy VQA, but improvements are modest (except RefCOCO where LocCa dominates)
- **Absolute DocVQA score of 65.9 is weak** — SOTA document models are 85+
- **InfoVQA at 37.1 is particularly poor** — this benchmark has dense infographic text and is the most direct proxy for "small text on a complex layout"
- **No OmniDocBench numbers** reported in the paper
- **No UI benchmark** (ScreenSpot, VisualWebBench, WebSRC) reported

**This IS indirect evidence** that text-heavy content is a weakness, even though the paper never frames it as a limitation.

## Known weaknesses (inferred, not cited)

The SigLIP 2 paper has **no dedicated limitations section**. Neither the paper, HF model card, nor HF blog discusses failure modes on text-heavy, document, UI, or screen-capture content. The **weaknesses listed below are inferences** grounded in training data and benchmark numbers, not quoted paper statements.

1. **No UI/screen-capture data in WebLI training** — the model hasn't seen much screen content during pretraining
2. **Weak absolute DocVQA / InfoVQA numbers** — even at 384² with LocCa, SigLIP 2 is not a document-grade encoder
3. **384² resolution limit for text legibility** — our own pixel arithmetic: 1920×1080 screen downscaled to 384² loses ~25× in pixel count, causing 12pt UI text (~16px tall at 1080p) to collapse to ~3px. Below practical legibility threshold. **This is an inference, not a SigLIP 2 paper claim.**
4. **Text encoder capped at 64 tokens** (community-reported, not a vision-side issue)

## Competitors (other vision towers for VLMs)

- **CLIP ViT-L** — older baseline, weaker than SigLIP on most benchmarks
- **DINOv2** — self-supervised, no text pretraining, better dense features but no zero-shot classification
- **InternViT** — InternVL's custom encoder, trained at **448² with dynamic high-res tiling**. Generally **stronger on document benchmarks** than SigLIP-family. Usual counterexample cited when SigLIP struggles on dense documents.
- **ConvNeXt-based encoders** — various, depends on model

**For future work**: if the study finds Molmo 2 consistently fails on small UI text, testing whether a Molmo 2 variant with InternViT or a higher-resolution SigLIP 2 variant would be the natural follow-up.

## Adoption

**Confirmed VLM users of SigLIP 2**:
- **Molmo 2** (Ai2) — So400m/14 384
- **PaliGemma 2** (Google DeepMind)
- **Gemma 3** vision tower — likely SigLIP-family, exact variant needs verification

**Not used by** (for clarity):
- Gemma 4 — uses its own vision encoder (~150M for E-series, ~550M for 26B/31B; not disclosed as SigLIP)
- Gemini — opaque, proprietary

## Connections

### Sources
- [SigLIP 2 research notes](../../raw/siglip2-research.md) — full extraction, benchmark tables, training data details

### Related entities
- [Molmo 2](molmo-2.md) — uses SigLIP 2 as its vision encoder at 384² single-crop for video frames

### Concepts
- [Video tokenization across VLMs](../concepts/video-tokenization.md) — how SigLIP 2's 729 patches pool to ~81 tokens/frame via Molmo 2's 3×3 attentional pooling

### Studies
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — tests SigLIP 2 indirectly (as Molmo 2's backbone) against Gemma 4's 550M encoder and Gemini's opaque vision tower on UI-heavy video

## Open questions

1. **Why did Molmo 2 choose 384² over 512² or NaFlex?** No paper justification. Probably Molmo 1 compat, but could be leaving capability on the table for UI content specifically.
2. **Does a Molmo 2 variant with `siglip2-so400m-patch16-512` or NaFlex perform better on computer-use video?** Untested. Natural follow-up if the primary study shows Molmo 2 underperforming on small-text tasks.
3. **How does SigLIP 2 compare to InternViT on document/UI content specifically?** Anecdotally InternViT is stronger but no head-to-head benchmark published.
4. **Does the SigLIP 2 LocCa objective transfer OCR capability to UI content?** LocCa captioning training would have seen web screenshots but not native UI captures. Partial transfer likely; magnitude unknown.
