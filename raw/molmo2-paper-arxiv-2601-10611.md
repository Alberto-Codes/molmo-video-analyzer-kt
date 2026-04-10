# Molmo 2 paper extraction notes

**Source**: Clark, Zhang, Ma, Park, et al. "Molmo2: Open Weights and Data for Vision-Language Models with Video Understanding and Grounding." arXiv:2601.10611 (Ai2, December 2025).

Fetched and synthesized 2026-04-10 via research subagent.

## Canonical paper references

- arXiv: https://arxiv.org/abs/2601.10611
- HuggingFace paper page: https://huggingface.co/papers/2601.10611
- alphaXiv v3 overview: https://www.alphaxiv.org/overview/2601.10611v3
- Code: https://github.com/allenai/molmo2
- Ai2 blog: https://allenai.org/blog/molmo2
- Tech report PDF: https://www.datocms-assets.com/64837/1766008501-molmo2-tech-report.pdf

## Gemini naming — resolved

The paper uses the exact string **"Gemini 3 Pro"** (citation [45]). It does NOT say "Gemini 3.1 Pro" anywhere. The paper was frozen before the Gemini 3.1 Pro release (Feb 19, 2026) and the Gemini 3 Pro discontinuation (March 26, 2026).

Other Gemini variants cited in the paper:
- Gemini 2.5 Pro [25]
- Gemini 2.5 Flash [25]
- Gemini-Robotics-ER-1.5 [1]

**No API endpoint string, date stamp, or version suffix** (e.g. `gemini-3-pro-preview-12-2025`) is given in the paper, README, or blog.

Google's docs treat Gemini 3 Pro and Gemini 3.1 Pro as distinct SKUs with separate pages and deprecation timelines. Most likely: **Molmo 2 tested against the original Gemini 3 Pro preview before 3.1 Pro was released**. The Molmo 2 claim does not carry over to Gemini 3.1 Pro without re-evaluation.

## Video tracking benchmarks (Molmo2-8B vs Gemini 3 Pro, J&F)

| Benchmark | Molmo2-8B | Gemini 3 Pro | Delta |
|---|---:|---:|---:|
| MeViS (valid) | 62.3 | 42.5 | +19.8 |
| MeViS (valid-u) | 70.8 | 51.1 | +19.7 |
| Ref-YT-VOS (valid) | 70.2 | 55.0 | +15.2 |
| Ref-DAVIS (valid) | 72.7 | 66.6 | +6.1 |
| ReasonVOS (valid) | 65.8 | 52.6 | +13.2 |
| **Molmo2-Track overall** | **56.2** | **44.6** | +11.6 |

The headline blog claim "beats Gemini 3 Pro by a wide margin" corresponds to the MeViS and Molmo2-Track rows. The Ref-DAVIS gap is much narrower (+6.1 J&F).

**Video pointing** (complementary to tracking): 38.4 vs 20.0 F1. Secondary metrics (F1, HOTA) are also reported.

**Evaluation protocol**: Molmo 2 produces point tracks; evaluation converts points to segmentation masks using **SAM 2**, then computes standard J&F against mask ground truth.

## Domain coverage — NO computer-use / screen recording

**Explicitly NOT mentioned anywhere in the paper**:
- Computer-use video
- Screen recordings
- GUI video
- Software workflow benchmarks

All five video tracking benchmarks (MeViS, Ref-YT-VOS, Ref-DAVIS, ReasonVOS, Molmo2-Track) are **natural-scene referring object segmentation** corpora. **Any claim about Molmo 2 on computer-use video is extrapolation beyond the paper's evidence.**

This is the single most important methodological caveat for our comparison study.

## Token cost and frame limits — now resolved

From the paper methodology section:

- **Frame sampling rate**: **S = 2 FPS** (not the 1 FPS default the HF card implies — this is twice the Gemini/Gemma default rate)
- **Max frames**: F = 128 (standard) or F = 384 (long-context SFT stage and long-context inference)
- **Per-frame token count**: **~81 vision tokens/frame** (729 SigLIP patches pooled via 3×3 attentional pooling)
- **Total vision token budget**:
  - 128 frames × 81 = ~10,368 tokens
  - 384 frames × 81 = ~31,104 tokens
- **Max sequence length**:
  - 36,864 for 4B/8B
  - 65,536 for O-7B

These numbers close the "undisclosed token cost" gap in the HF card notes.

## Vision encoder — full detail beyond "SigLIP 2"

- **Backbone**: SigLIP 2 So400m/14 at 384×384 input resolution
- **Size**: 380M parameters, 27 layers, 1152 hidden dim
- **Patch size**: 14, giving 27×27 = 729 patches per frame
- **Feature extraction**: Concatenates features from the **3rd-to-last (layer 25)** and **9th-from-last (layer 19)** ViT layers. Inherited from Molmo 1 (not novel to Molmo 2).
- **Frame aggregation**: Per-frame independent encoding. **No temporal conv, no cross-frame ViT attention.** Temporal mixing happens only in the LLM, via bidirectional attention across vision tokens.
- **Pooling**: Multi-headed attentional pooling with the **mean of patches in each window as the query**.
  - Image pooling windows: 2×2
  - Video pooling windows: 3×3
  - Shared parameters across modalities
- **Projection**: SwiGLU MLP; intermediate dim varies by backbone (9728 for 4B, 12288 for 8B, 100352 for O-7B)
- **Image tiling**: K = 8 crops training, K = 24 crops inference
- **Video tiling**: **Single crop per frame** (no tiling for videos — another source of resolution loss for fine UI detail)
- **Bidirectional vision, causal text (PrefixLM)**: Vision tokens attend bidirectionally across all frames and images in the LLM; text stays causal. **Requires SDPA, not FlashAttention-2.**

## Training mixture (SFT stage)

- 18.2% video QA
- 13.6% video pointing
- 13.6% video tracking
- 22.7% image QA
- 9.1% image pointing
- Rest: captions + NLP
- **Total**: 8.9M examples across 104 datasets

## New Molmo 2 video datasets

All sourced from **natural video**. None are UI/GUI/screen-capture.

- **Molmo2-VideoPoint**: 650k instances from 280k natural videos
- **Molmo2-VideoTrack**: 15k queries over 3.6k clips
- **Molmo2-Cap**: 431k clip-level captions across 100k+ unique videos (from the blog)

## Known / implicit domain mismatches for computer-use

1. **SigLIP 2 trained primarily on natural images.** Small fonts, cursors, and menu state transitions are out-of-distribution.
2. **384×384 encoder resolution** will destroy legibility of typical text-dense UI captures. A full-HD screen at 1920×1080 downscales by ~5× linearly (~25× in pixel count). Small UI text becomes unreadable.
3. **Pointing output normalized to 0-1000 coordinates** — fine for screenshots as a coordinate system, but the underlying vision encoder's ability to precisely locate UI elements is unvalidated.
4. **Single crop per video frame** (no tiling) — further reduces effective resolution for video input vs image input where up to 24 crops are used at inference.

## SlowFast inference strategy (Appendix E)

Query-driven frame selection with 50% global + 50% local top-scoring frames. Matches 224-frame accuracy using **~43% fewer vision tokens**. Falls back to periodic sampling when FPS ≥ 2.

**Potentially useful for long computer-use sessions where most frames are static** — most of a screen recording is idle frames between actions. SlowFast-style selection could concentrate attention on the frames that actually change.

## Wiki correction flag (for vllm-kt, not this kt)

The sibling `../vllm-kt/wiki/entities/molmo-2.md` has a stale number:
> "56.2 avg across 5 benchmarks (vs Gemini 3 Pro ~44)"

Actual from current v3 paper:
- 56.2 is **Molmo2-Track overall** (a single aggregate), NOT the 5-benchmark average
- 5-benchmark Molmo2-8B average: ~68.4 J&F (averaging MeViS-valid, MeViS-valid-u, Ref-YT-VOS, Ref-DAVIS, ReasonVOS)
- The "~44" for Gemini appears to match 44.6 (Molmo2-Track), not a 5-benchmark average either

The "41.1" number in the old vllm-kt wiki may be a v1/v2 preprint figure that was revised. Worth reconciling against the v3 PDF directly when we revisit vllm-kt.
