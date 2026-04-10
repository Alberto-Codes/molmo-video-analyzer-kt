# SigLIP 2 research notes

**Source**: research subagent, 2026-04-10. Fetched the SigLIP 2 paper + HF model card + related docs to verify the "unreadable small UI text at 384²" claim and document what SigLIP 2 actually is.

## TL;DR

1. **SigLIP 2 paper**: Tschannen et al, Google DeepMind, arXiv:2502.14786 (Feb 2025)
2. **Training data** is WebLI — **90% English web image-text pairs, NO disclosed UI/screen-capture/document augmentation**
3. **The "unreadable UI text at 384²" claim is OUR inference, NOT a cited fact.** The SigLIP 2 paper has no limitations section discussing this.
4. **Molmo 2 chose SigLIP 2 384² but could have chosen 512² or NaFlex** — both exist, the NaFlex variants are explicitly pitched for "OCR tasks" and "document understanding". No Molmo 2 paper justification for the 384² choice.
5. **SigLIP 2's absolute numbers on text-heavy benchmarks are weak** (DocVQA 65.9, InfoVQA 37.1 under PaliGemma eval). This IS indirect evidence that text-heavy content is a weakness, even without an explicit paper statement.
6. The **pixel arithmetic** is real: 1920×1080 → 384² is ~25× fewer pixels, 12pt UI text (~16px tall at 1080p) collapses to ~3px — below the practical legibility threshold regardless of which encoder you use.

## Paper overview

**Tschannen, Kumar, Mustafa, et al. "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features." arXiv:2502.14786. Google DeepMind, Feb 2025.**

## Architecture — So400m/14 at 384² (the variant Molmo 2 uses)

| | |
|---|---|
| Parameters | ~400M |
| Patch size | 14 |
| Grid at 384² | 27×27 = **729 tokens/image** |
| Hidden dim | 1152 |
| Layers | 27 |
| MHA heads | 16 |
| MLP dim | 4304 |
| Vocabulary | 256k (Gemma tokenizer) |
| Text encoder context | 64 tokens |

**"So400m"** = Shape-Optimized ~400M-parameter ViT from Alabdulmohsin et al. 2023 — width/depth chosen via compute-optimal shape search, between ViT-L (303M) and ViT-g (1B).
**"/14"** = 14-pixel patch size.

## Training objective — four losses combined

1. **Sigmoid contrastive loss** (inherited from SigLIP 1) — per-pair sigmoid, no global softmax normalization. Enables batch-size-independent training.
2. **LocCa decoder / captioning loss** — parallel text decoder trained on:
   - Holistic captioning
   - Bounding-box prediction from region captions
   - Region caption prediction from bboxes
3. **Self-distillation** (added only in final 20% of training): global-local loss + masked prediction loss (50% patch masking) with EMA teacher
4. **Online data curation** (ACID-style hard-example mining)

**Differences from SigLIP 1**: SigLIP 1 was sigmoid contrastive only. SigLIP 2 adds LocCa decoder, self-distillation, masked prediction, more multilingual data, NaFlex variants, larger Gemma-tokenizer text tower.

## Training data — critical for our study

Per the paper: **"90% of the training image-text pairs is sourced from English web pages, and the remaining 10% from non-English web pages"**. Dataset is WebLI (Google's proprietary multilingual web image-text corpus, same as SigLIP 1 and PaliGemma).

**No OCR-specific, document, UI, or screen-capture augmentation is disclosed.**

The LocCa decoder objective does implicitly encourage text-reading because captioning web images often requires reading embedded text ("Pretraining an image encoder with a language decoder for captioning and referring expression comprehension was shown to improve OCR capabilities"). But this is incidental, not deliberate UI/document training.

**Implication for our study**: SigLIP 2 was trained on natural web imagery. Our test input is screen recordings of UI interactions. This is an **out-of-distribution domain**, even if SigLIP 2's LocCa objective gives it some OCR capability as a side effect.

## Variants and resolutions available

SigLIP 2 ships a much broader grid than SigLIP 1:

| Size | Params | Fixed resolutions (patch) | NaFlex |
|---|---|---|---|
| Base (B) | 86M | 224, 256, 384, 512 (p16); 256 (p32) | Yes (p16) |
| Large (L) | 303M | 256, 384, 512 (p16) | No |
| **So400m** | **~400M** | **224, 384 (p14); 256, 384, 512 (p16)** | **Yes (p16)** |
| Giant-opt (g) | ~1B | 256, 384 (p16) | No |

**Molmo 2's choice**: `siglip2-so400m-patch14-384` — the direct drop-in replacement for the SigLIP 1 So400m/14 384 used in Molmo 1 and PaliGemma 1.

**Alternatives Molmo 2 could have chosen but didn't**:
- `siglip2-so400m-patch16-512` — same model size, **higher resolution** (512² with 16-patch = 32×32 = 1,024 tokens/image)
- `siglip2-so400m-patch16-naflex` — **NaFlex variant**, explicitly pitched in the HF blog as *"useful for OCR tasks (minimal aspect ratio distortion) and document understanding (appropriate resolution handling)"*

**No Molmo 2 paper passage justifies 384² over these alternatives.** The choice appears driven by drop-in backward compatibility with the Molmo 1 recipe (same connector architecture, same pool sizes, same patches-per-image counts), not by a principled analysis of resolution tradeoffs.

**This is worth flagging in the study.** A follow-up question: would Molmo 2 with `siglip2-so400m-patch16-512` perform substantially better on computer-use video? The answer is untested.

## Known strengths

- Outperforms SigLIP 1 at all scales on ImageNet zero-shot, COCO retrieval, PaliGemma downstream transfer
- Much stronger localization (RefCOCO L/16 256px: 67.33 → 86.04) due to LocCa
- Better dense prediction (segmentation, depth) from self-distillation + masked prediction
- Stronger multilingual performance from the 10% non-English + de-biased data

## Known weaknesses / limitations

**The SigLIP 2 paper has NO dedicated limitations section.** Neither the paper, HF model card, nor HF blog discusses failure modes on text-heavy, document, UI, or screen-capture content. No quantification of resolution effects on small-text legibility.

The **only indirect acknowledgment** of resolution mattering for text is the existence of higher-resolution variants (512²) that perform better on TextVQA/DocVQA (see benchmarks below). The paper does not say "text below N pixels cannot be recognized" or equivalent.

**Text encoder is capped at 64 tokens** — a community-reported practical limitation.

## Benchmarks relevant to text-dense content

From the SigLIP 2 paper (PaliGemma evaluation protocol, So400m/384):

| Benchmark | SigLIP 1 | SigLIP 2 | Delta |
|---|---:|---:|---:|
| TextVQA | 69.7 | **74.0** | +4.3 |
| DocVQA | 62.7 | **65.9** | +3.2 |
| InfoVQA | 34.7 | **37.1** | +2.4 |
| OCR-VQA | 74.4 | 75.2 | +0.8 |
| TextCaps (CIDEr) | 145.0 | 150.9 | +5.9 |
| RefCOCO (L/256) | 67.33 | **86.04** | +18.7 |

**Interpretation**:
- SigLIP 2 is measurably better than SigLIP 1 on text-heavy VQA
- Absolute DocVQA score of **65.9 is weak** (SOTA document models are 85+)
- **InfoVQA at 37.1 is particularly poor** — this benchmark has dense infographic text and is the most direct proxy for "small text on a complex layout"
- **No OmniDocBench numbers** reported in the paper
- **No UI benchmark** (ScreenSpot, VisualWebBench, WebSRC) reported

This IS indirect evidence that text-heavy content is a weakness — the paper just doesn't frame it as a limitation.

## Adoption

**Confirmed VLM users of SigLIP 2**:
- **PaliGemma 2** (Google) — explicitly
- **Molmo 2** (Ai2) — So400m/14 384
- **Gemma 3** (likely SigLIP-family; needs verification)

**Competitors for the vision-tower slot in VLMs**:
- CLIP ViT-L
- DINOv2 (self-supervised, no text pretraining)
- **InternViT** — InternVL's custom encoder, trained at 448² with **dynamic high-res tiling**, generally **stronger on document benchmarks** than SigLIP-family. Usual counterexample cited when SigLIP struggles on dense documents.
- ConvNeXt-based encoders

## Loss function details

**Sigmoid vs softmax contrastive (CLIP)**: Sigmoid treats each (image, text) pair as independent binary classification — no batch-wide normalization. Batch-size-independent, works well at small batches, scales to 1M batch size, more compute-efficient. Practical difference downstream is modest on standard benchmarks; the value is cheaper training.

**Training compute**: "up to 2048 TPU-v5e chips" per HF model card.

## Critical research question — the "unreadable UI text" claim

**Verdict: this is OUR inference, not a cited fact.**

Neither the SigLIP 2 paper, the HF model card, nor the HF blog explicitly states that small UI text becomes unreadable after downscaling to 384². There is no quoted passage saying "text below N pixels cannot be recognized" or "screen captures should be tiled/cropped".

**What the sources DO support** (weaker claims we CAN cite):

1. **No UI/screen-capture augmentation** in SigLIP 2 training data (paper sec. on training data) — the model has not seen much screen content during pretraining
2. **512² variants exist** and the HF blog explicitly pitches NaFlex variants as *"useful for OCR tasks (minimal aspect ratio distortion) and document understanding (appropriate resolution handling)"* — direct quote
3. **Weak absolute DocVQA 65.9 and InfoVQA 37.1** under PaliGemma eval — even at 384² and with LocCa, SigLIP 2 is not a document-grade encoder
4. **Molmo 2 compensates for 384² resolution on images** via multi-crop (1 base + up to K=24 high-res crops, per Molmo 2 wiki), but on **video frames uses single-crop only** — meaning video frames are genuinely downsampled to 384² without compensation

**Recommended framing for the study**:

The "small UI text unreadable at 384²" claim should be rewritten as an **extrapolation** grounded in:
- (a) pixel-scaling arithmetic: 1920×1080 → 384² is ~25× fewer pixels, 12pt UI text ~16px tall collapses to ~3px
- (b) absence of UI/screen-capture data in WebLI (paper, sec. on training data)
- (c) SigLIP 2's weak absolute DocVQA 65.9 / InfoVQA 37.1 (paper, PaliGemma eval)
- (d) Molmo 2's single-crop video-frame pipeline that bypasses the multi-crop escape hatch

**Flag as extrapolation, not cited fact** in the study methodology.

## Why Molmo 2 chose SigLIP 2 384² (unjustified in paper)

The Molmo 2 paper (arXiv:2601.10611) abstract is not explicit about the choice. Based on context:
- Molmo 1 used SigLIP 1 So400m/14 384
- Molmo 2 reuses the same connector architecture, same pool sizes, same patches-per-image counts

**The choice appears driven by drop-in backward compatibility with the Molmo 1 recipe**, not a principled analysis of higher-resolution alternatives. **No Molmo 2 paper passage justifies 384² over 512² or NaFlex.** Worth flagging as an open question in the Molmo 2 entity page.

## Sources

- [SigLIP 2 paper arXiv:2502.14786](https://arxiv.org/abs/2502.14786) — Tschannen et al, Feb 2025
- [SigLIP 1 paper arXiv:2303.15343](https://arxiv.org/abs/2303.15343) — Zhai et al, 2023
- [HF blog: SigLIP 2](https://huggingface.co/blog/siglip2)
- [HF model card: google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384)
- [HF collection: SigLIP 2 variants](https://huggingface.co/collections/google/siglip2-67b5dcef38c175486e240107)
- [big_vision SigLIP 2 README](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/image_text/README_siglip2.md)
- [Transformers docs: SigLIP 2](https://huggingface.co/docs/transformers/model_doc/siglip2)
