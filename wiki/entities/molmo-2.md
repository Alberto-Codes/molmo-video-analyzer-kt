---
title: "Molmo 2"
type: entity
tags: [molmo2, ai2, vlm, video, open-weights, pointing, tracking, siglip2, qwen3, arxiv-2601.10611]
created: 2026-04-10
updated: 2026-04-10
first_pass_verdict: "fails catastrophically on computer-use video — 2.02 / 5 overall vs Gemini 2.5 Pro 4.52"
sources: [molmo2-hf-card, molmo2-blog, molmo2-paper]
---

# Molmo 2

Ai2's open vision-language model family, released 2026. Native video input, explicit pointing/tracking grounding, and the claim — from the official blog — that the 8B variant **"beats Gemini 3 Pro on natural-scene video tracking by a wide margin"**.

> **⚠️ First-pass empirical result (2026-04-10)**: that claim **does not transfer to computer-use video.** On 48 chunks of `computeruse-data-psai` screen recordings, Molmo 2-8B scored **2.02 / 5 task-level overall**, vs 4.52 for Gemini 2.5 Pro — a 2.5-point gap (half the full rubric range). Per-axis: text reading 1.87, action accuracy 1.18, task understanding 1.66, hallucination absence 1.21. Only application recognition (3.98) was in the pack. Sample failure: on an Apple iPhone release-date task, Molmo 2 fabricated "iPhone 16e" and "iPhone 16 Pro Max" with specific 2025 dates that weren't in the video. Full results in the [study Results section](../studies/vlm-computer-use-comparison.md#results-first-pass--2026-04-10). The disconfirmation is exactly what caveat 2 of the methodology predicted: the paper's tracking evaluation was on natural-scene YouTube/stock-footage video with **zero UI or screen-capture content** in training (see the critical caveat later on this page). Domain transfer fails.
>
> **Caveats on the first pass**: Molmo 2 was sampled at ~1 FPS (vLLM default), not its native 2 FPS. Pre-registered follow-up: re-run at 2 FPS to quantify the delta. Also, the judge was Gemini 2.5 Pro; a secondary judge (GPT-4o or Claude) has not yet validated the scores, though Gemini self-preference would not affect the Molmo 2 ranking (Gemini has no reason to favor Ai2).

**License**: Apache 2.0 across the family (Ai2 Responsible Use Guidelines).
**Home**: [allenai.org/blog/molmo2](https://allenai.org/blog/molmo2), [playground](https://playground.allenai.org/?model=molmo2-8b).

## Family

| Variant | Backbone | Vision | Flagship? | Avg on 15 academic benchmarks |
|---|---|---|:---:|---:|
| **Molmo 2-8B** | Qwen3-8B | SigLIP 2 (so400m-patch14-384) | **Yes** | **63.1** |
| **Molmo 2-4B** | Qwen3-4B | SigLIP 2 (so400m-patch14-384) | — | 62.8 |
| **Molmo 2-7B** | (earlier, older) | — | — | 59.7 |
| **Molmo 2-O-7B** | Olmo-based | — | — | — (fully-open end-to-end flow) |
| Specialized pointing/tracking variants | varies | — | — | — |

**Key observation**: Molmo 2-4B is only 0.3 points behind 8B on the benchmark aggregate. For RTX 4090 work (24 GB VRAM), 4B is the sweet spot. For H100 or server deployments, 8B is the canonical choice.

Molmo 2-O-7B is **Olmo-based** (Ai2's own LM) rather than Qwen3 — positioned as the "fully open end-to-end" story (open data, open weights, open base model lineage). Slightly weaker than the Qwen3-based variants but better provenance auditability.

## Architecture (8B canonical)

- **Language backbone**: Qwen3-8B
- **Vision tower**: SigLIP 2 `so400m-patch14-384`
- **Not a MoE**
- Native video input (single/multi-video QA with pointing and tracking)
- Supports mixed image-video understanding

**Important**: the Qwen3-8B backbone means Molmo 2-8B inherits Qwen3's thinking-mode behavior. You **must** pass `enable_thinking=false` or equivalent, or the model burns its generation budget on internal `<think>...</think>` sequences with no visible output. This bit the author on Qwen3-4B during 2026-04-07 NIAH validation in the sibling `vllm-kt` project — the model scored 0/20 before the thinking flag was set. Same gotcha applies here.

## Video input (resolved from paper arXiv:2601.10611)

The HF card was sparse on frame budgets. The arXiv paper ([source page](../sources/molmo2-paper.md)) closes the gap:

- **Default sampling rate**: **2 FPS** — *double* the Gemini/Gemma default of 1 FPS. This is important for fair comparison: running all three models at their defaults gives Molmo 2 twice the temporal resolution. Either match rates (drop Molmo 2 to 1 FPS) or acknowledge the asymmetry.
- **Max frames**: **128 standard / 384 long-context** (via long-context SFT stage and long-context inference mode)
- **Tokens per frame**: **~81 vision tokens/frame** (729 SigLIP patches pooled through a 3×3 attentional pooling window)
- **Total vision budget**: 128 × 81 = **10,368 tokens** (standard) / 384 × 81 = **31,104 tokens** (long)
- **Max sequence length**: **36,864** (4B/8B), **65,536** (O-7B)
- **Recommended max FPS for tracking tasks**: `max_fps=8` (explicit in the HF card code comment)

```python
# From the HF card — minimal video inference example
dict(
    type="video",
    video="https://example.com/clip.mp4",
    max_fps=8,
)
```

### SlowFast inference (Appendix E of the paper)

Query-driven frame selection — 50% globally sampled frames + 50% local top-scoring frames. Matches full 224-frame accuracy with **~43% fewer vision tokens**. Falls back to periodic sampling when FPS ≥ 2.

**Potentially useful for long computer-use clips** where most frames are idle. Worth investigating for the study if we want to run on clips longer than the 128-frame cap.

## Pointing and tracking

Unique to Molmo 2 (vs Gemma 4 and Gemini) — the model produces **grounded outputs** with explicit 2D coordinates for identified objects, normalized to **0-1000 coordinate space**. "Counting-by-pointing" is one of the headline capabilities. Multi-object tracking uses persistent IDs across frames.

For a computer-use video study, this means Molmo 2 can in principle **point at UI elements** as part of its description ("the user clicked the button at (432, 280)"). Gemma 4 and Gemini describe actions textually without coordinate grounding. This is a **differentiator**, not just a benchmark footnote, and the study should exercise it.

**Important caveat for UI work**: Molmo 2's training data is **natural video only** (Molmo2-VideoPoint: 650k instances from natural videos; Molmo2-VideoTrack: 15k queries from 3.6k natural clips). The pointing-at-UI capability is a domain-transfer claim, not a tested capability.

## Vision encoder — full detail

From the paper:

- **Backbone**: SigLIP 2 So400m/14 at **384×384 input resolution**
- **Size**: 380M params, 27 layers, 1152 hidden
- **Patches**: 14×14, yielding 27×27 = **729 patches per frame**
- **Feature extraction**: Concatenates layer 25 (3rd-to-last) + layer 19 (9th-to-last) ViT features (inherited from Molmo 1)
- **Frame aggregation**: **Per-frame independent encoding.** No temporal conv, no cross-frame ViT attention. Temporal mixing happens only in the LLM via bidirectional attention over vision tokens (PrefixLM).
- **Pooling**: Multi-headed attentional pooling with the mean of patches in each window as the query. **2×2 windows for images, 3×3 for video** (shared params).
- **Image tiling**: K=8 training, **K=24 inference crops** (meaning a high-res image is split into 24 sub-tiles)
- **Video tiling**: **single crop per frame** — no tiling for videos. **Further resolution loss** vs image input.
- **Projection**: SwiGLU MLP; intermediate dim 9728 (4B), 12288 (8B), 100352 (O-7B)
- **Attention implementation**: **Requires SDPA, not FlashAttention-2.** The bidirectional vision attention breaks FA-2's causal-only assumption.

### Implications for computer-use video (framing note)

These are **inferences**, not SigLIP 2 paper claims. See the [SigLIP 2 entity](siglip2.md) page for the full research pass on whether the paper acknowledges these limitations directly. **Short answer**: it doesn't — SigLIP 2 has no dedicated limitations section discussing text legibility at 384². What follows is extrapolation grounded in pixel arithmetic, training data gaps, and the weak absolute scores on text-heavy benchmarks like InfoVQA.

1. **378×378 encoder resolution for video mode** (our inference, grounded in pixel arithmetic; **verified 2026-04-10** from `video_preprocessor_config.json` in the HF cache — the earlier "384×384" claim on this page was based on the SigLIP 2 checkpoint name `so400m-patch14-384`, which is the image-mode native resolution; Molmo 2's video processor actually resizes video frames to **378×378** before passing through the same encoder). A 1920×1080 screen downscales **5.08× linearly** / ~25.8× in pixel count. 12pt UI text (~16px tall at 1080p) collapses to **~3.15 px** per character at 378². **First-pass empirical confirmation**: Molmo 2-8B scored 1.87 / 5 on text_reading vs Gemini 2.5 Pro's 4.80, representative failure mode was fabricating "iPhone 16e" and fake 2025 dates on an Apple newsroom task. **Sub-legible for small UI text confirmed.**
2. **Single-crop video** means you can't get high-resolution detail via tile-based upsampling the way you can for images (K=24 crops at inference).
3. **SigLIP 2 was trained on WebLI** (90% English web image-text pairs) with **no disclosed UI / screen-capture / document augmentation**. Cursors, menu state transitions, small font rendering on desktop UIs are all out-of-distribution for the encoder even if LocCa gives it some incidental OCR capability.
4. **Weak absolute scores on text-heavy benchmarks**: SigLIP 2 under PaliGemma eval scores **DocVQA 65.9** and **InfoVQA 37.1** — significantly below document-specialized encoders like InternViT. This is indirect evidence that text-heavy content IS a weakness, even though the paper doesn't frame it that way.
5. **Higher-resolution SigLIP 2 variants exist** (`siglip2-so400m-patch16-512`, NaFlex variants explicitly pitched for "OCR tasks" and "document understanding"). **Molmo 2 chose 384² anyway**, probably for drop-in Molmo 1 compatibility. No paper justification for the choice. Worth flagging as an open question — would a Molmo 2 variant with the 512² or NaFlex encoder perform better on computer-use video? Untested.
6. **SDPA requirement** means no FlashAttention-2 speedups on these runs — expect slower inference than comparable open models of the same parameter count.

## Training data

From the blog:
- **9.19M videos** in the training corpus (vs 72.5M for Meta's PerceptionLM)
- **Nine new datasets** created specifically for Molmo 2 training
- **Molmo2-Cap**: 431,000 clip-level captions across 100,000+ unique videos
- Datasets available in the [Molmo 2 Data Collection](https://huggingface.co/collections/allenai/molmo2-data)

The "open data" story is stronger than typical open-weights releases — Ai2 publishes the training datasets, not just the checkpoints.

## Benchmarks reported

### 15 academic benchmarks (aggregate, from HF card)

| Model | Avg | Notes |
|---|---:|---|
| Gemini 2.5 Flash | **66.7** | closed baseline |
| GPT-5 mini | 65.0 | closed baseline |
| **Molmo 2-8B** | **63.1** | strongest open |
| Molmo 2-4B | 62.8 | efficient variant |
| Qwen3-VL-4B | 58.1 | open competitor |
| Molmo 2-7B | 59.7 | older Molmo 2 |
| InternVL3.5-4B | 53.4 | open competitor |

### Video tracking (from paper, now with exact numbers)

Molmo 2-8B vs **Gemini 3 Pro** on referring object segmentation (J&F):

| Benchmark | Molmo2-8B | Gemini 3 Pro | Delta |
|---|---:|---:|---:|
| MeViS (valid) | 62.3 | 42.5 | **+19.8** |
| MeViS (valid-u) | 70.8 | 51.1 | +19.7 |
| Ref-YT-VOS (valid) | 70.2 | 55.0 | +15.2 |
| Ref-DAVIS (valid) | 72.7 | 66.6 | +6.1 |
| ReasonVOS (valid) | 65.8 | 52.6 | +13.2 |
| **Molmo2-Track overall** | **56.2** | **44.6** | **+11.6** |

**Video pointing**: 38.4 vs 20.0 F1.

The "beats Gemini 3 Pro by a wide margin" headline refers to MeViS and Molmo2-Track; Ref-DAVIS is a narrower win. The evaluation uses SAM 2 as a conversion layer (Molmo 2 outputs point tracks, SAM 2 converts to masks, J&F computed against mask ground truth).

**⚠️ CRITICAL CAVEAT ON THIS CLAIM**: All five benchmarks are **natural-scene referring object segmentation** — zero computer-use / GUI / screen recording in the paper's evaluation. The claim does NOT transfer to computer-use video by construction; it has to be re-tested.

**⚠️ ADDITIONAL CAVEAT**: Gemini 3 Pro is the **discontinued preview** (removed from Vertex AI on 2026-03-26). Gemini 3.1 Pro (the successor) is a different model and would need to be re-tested. See [Gemini entity page](gemini.md) for details.

### Narrative claims from the blog (qualitative)

- Image QA (11-benchmark average): 8B leads all open-weight models, "just behind GPT-5 and GPT-5 mini"
- Short-video QA: 8B posts "the best open-weight score"
- Human preference: 8B **"outperforms GPT-5 and Claude Sonnet 4.5"** on Ai2's eval
- Long-video QA: "larger proprietary systems maintain a clear lead"

## Training data and mixture

From the paper (SFT stage):
- **45.4% video** (18.2% QA + 13.6% pointing + 13.6% tracking)
- **31.8% image** (22.7% QA + 9.1% pointing)
- Rest: captions + NLP
- Total: **8.9M examples across 104 datasets**

New video datasets:
- **Molmo2-VideoPoint**: 650k instances from 280k natural videos
- **Molmo2-VideoTrack**: 15k queries over 3.6k clips
- **Molmo2-Cap**: 431k clip-level captions across 100k+ unique videos

**All training video is natural-scene**. None is UI/GUI/screen-capture. This is a structural reason to expect domain transfer gaps on computer-use video.

## Inference frameworks

- **HF transformers**: supported, primary documented path
- **vLLM**: works in practice (confirmed by Alberto's `../molmo-video-analyzer` running Molmo2-4B and 8B on RTX 4090 via vLLM), but **not mentioned on the HF card**. Community-supported rather than Ai2-endorsed.
- **Ai2 Playground**: hosted demo for one-off exploration

## Hardware requirements (estimated)

| Variant | BF16 weights | Plus vision tower + KV cache | Fits RTX 4090 24GB? | Fits H100 80GB? |
|---|---:|---:|:---:|:---:|
| Molmo 2-4B | ~8 GB | ~12-14 GB | ✓ | ✓ |
| Molmo 2-8B | ~16 GB | ~20-22 GB | ✓ (tight with KV cache) | ✓ |

On RTX 4090: 4B is the safe choice, 8B is possible with shorter contexts. The `../molmo-video-analyzer` project has confirmed both work in practice.

## Connections

### Sources
- [Molmo 2 HF card notes](../sources/molmo2-hf-card.md) — raw fetch summary
- [Molmo 2 blog post notes](../sources/molmo2-blog.md) — the release announcement claims
- [Molmo 2 paper (arXiv:2601.10611)](../sources/molmo2-paper.md) — full methodology, exact video tracking numbers

### Related entities
- [SigLIP 2](siglip2.md) — the vision encoder (So400m/14 at 384²) that determines Molmo 2's vision tower limits
- [Gemma 4](gemma-4.md) — the open competitor (Google's family)
- [Gemini](gemini.md) — the closed frontier baseline, including the discontinued Gemini 3 Pro the paper tested against
- [LiteLLM](litellm.md) — the transport layer used to call Molmo 2 via `hosted_vllm/` prefix in the study

### Concepts
- [Video tokenization](../concepts/video-tokenization.md) — how Molmo 2 gets to ~81 tokens/frame via SigLIP 2 pooling
- [HF transformers vs vLLM for video](../concepts/hf-vs-vllm-for-video.md) — **Molmo 2 video is vLLM-only** (no HF `model_doc` on main)
- [Structured output for VLM video](../concepts/structured-output-for-vlm-video.md) — **open question**: does vLLM's xgrammar backend handle Molmo 2's multimodal + schema-constrained output? Undocumented; smoke test required
- [Video-to-action schemas](../concepts/video-to-action-schemas.md) — the unified schema the study prompts Molmo 2 to emit via `response_format` + one-shot example

### Studies
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — the comparison that's the reason this wiki exists

## Open questions for the study

1. **Does the "beats Gemini 3 Pro on video tracking" claim hold on computer-use video specifically?** That's a different domain than sports or scene understanding.
2. **What's the token cost per frame?** Need to measure empirically — the card doesn't say.
3. **What's the max frames per request for 4B vs 8B?** Probably differs with max_model_len.
4. **Does the pointing output format parse cleanly?** We need a parser if we want to use it for structured UI-element extraction in the study.
5. **Does Molmo 2's video QA actually use the audio track?** The card and blog are silent. If it's vision-only, that's a limitation vs Gemini (which processes both streams).
6. **How does the Qwen3 thinking-mode interact with video prompts?** Does the model think about the video before answering, and does that help or hurt accuracy?
