---
title: "Gemma 4"
type: entity
tags: [gemma, gemma-4, google, vlm, video, open-weights, moe, dense, vision]
created: 2026-04-10
updated: 2026-04-10
sources: [gemma4-hf-cards]
---

# Gemma 4

Google's April 2026 open multimodal model family. Spans **four size tiers** from mobile-class to server-class, with vision on all variants and audio on the smallest two. The 31B dense and 26B MoE are the realistic candidates for a computer-use video comparison study.

**License**: Apache 2.0 across the family.
**Training cutoff**: January 2025.

## Family overview

| Variant | Total | Effective/active | Layers | Context | Architecture | Vision encoder | Audio | Best hardware |
|---|---:|---:|---:|---:|---|:---:|:---:|---|
| **E2B-it** | 5.1B | 2.3B effective | 35 | 128K | Dense (Per-Layer Embeddings) | ~150M | ✓ | Mobile / laptop |
| **E4B-it** | 8B | 4.5B effective | 42 | 128K | Dense (PLE) | ~150M | ✓ | Laptop / RTX 4090 |
| **26B-A4B-it** | 25.2B | 3.8B active (MoE) | 30 | 256K | MoE (128 experts + 1 shared, 8 active) | **~550M** | ✗ | RTX 4090 (quant) / H100 |
| **31B-it** | 30.7B | 30.7B | 60 | 256K | Dense | **~550M** | ✗ | **H100 only** |

Two distinct families hiding inside "Gemma 4":

1. **E-series (E2B, E4B)** — mobile-class. Smaller ~150M vision encoder, audio support, 128K context, 512-token sliding window. Uses **Per-Layer Embeddings** (PLE) to reduce effective parameter count during inference.
2. **Large-series (26B MoE, 31B dense)** — server-class. ~550M vision encoder (**3.7× larger**), no audio, 256K context, 1024-token sliding window. Uses hybrid attention (local sliding window interleaved with full global).

**Critical insight for the comparison study**: **vision quality is NOT uniform across the Gemma 4 family**. The E-series has a qualitatively smaller vision tower than the 26B/31B. Comparing Molmo 2-4B to Gemma 4 E4B is not the same kind of comparison as Molmo 2-8B to Gemma 4 26B MoE. This asymmetry is worth calling out explicitly in the study methodology.

## Architecture (26B MoE A4B-it)

- **25.2B total, 3.8B active per token**
- 30 layers
- 8 active experts out of 128, plus 1 shared expert
- Sliding window attention with 1024-token window
- **Hybrid attention**: local sliding window interleaved with full global attention
- **Final layer is always global**
- 256K context
- Vocabulary 262K
- Thinking mode: outputs empty `<|think|>` tags when thinking is disabled (noisy but harmless)

## Architecture (31B dense)

- **30.7B dense params** — no MoE
- **60 layers** (twice the MoE variant)
- Same hybrid attention pattern
- **Global layers feature unified K=V with proportional RoPE (p-RoPE)** — the signature Gemma-family design choice
- Head dim / num heads / kv heads: **not published on the card**
- 256K context

## Architecture (E2B / E4B)

- Dense, with **Per-Layer Embeddings** (PLE) to reduce effective parameter count at inference
- E2B: 5.1B total → 2.3B effective
- E4B: 8B total → 4.5B effective
- Shorter context: 128K
- Tighter sliding window: 512 tokens
- Smaller vision tower (~150M) and audio encoder (~300M)
- Uses `AutoModelForMultimodalLM` or `AutoModelForCausalLM` depending on task

## Vision support (all variants)

- **Image**: native, variable resolution, variable aspect ratio
- **Video**: processed as **frame sequences** — **not a native temporal model**
- **Video constraint**: max ~60 seconds at ~1 FPS default
- **Vision token budget is a dial**: 70, 140, 280, 560, 1120 tokens per image
  - 70-280: classification, captioning, video understanding
  - 560-1120: OCR, document parsing, fine-grained detail
- **Default assumption for video work**: 280 tokens/image, but the card doesn't explicitly set a default

The **configurable token budget** is an important methodological knob for the study — it trades vision fidelity for compute/latency. We need to pin it to a single value and hold it constant across all Gemma 4 runs.

**Framing note**: Gemma 4 is **fundamentally an image model with frame sequences bolted on**, not a video-native architecture. Molmo 2 advertises native video; Gemini advertises video + audio stream processing. Gemma 4 samples frames from a video and treats them as N images. This matters for the study's fairness framing — the comparison is apples-to-oranges at the architectural level even if the prompt is identical.

## Benchmarks reported (26B A4B-it, from HF card)

| Category | Benchmark | Score |
|---|---|---:|
| OCR / Doc | OmniDocBench 1.5 | 0.149 edit dist (lower better) |
| Vision | MATH-Vision | 82.4% |
| Vision | MMMU Pro | 73.8% |
| Vision (med) | MedXPertQA MM | 58.1% |
| Long context | MRCR v2 8-needle 128K | 44.1% |
| Reasoning | AIME 2026 (no tools) | 88.3% |
| Reasoning | GPQA Diamond | 82.3% |
| Reasoning | MMLU Pro | 82.6% |
| Code | LiveCodeBench v6 | 77.1% |
| Code | Codeforces ELO | 1718 |

**E4B**: MMLU Pro 69.4%, AIME 2026 42.5%, LiveCodeBench v6 52.0%, GPQA Diamond 58.6%.
**E2B**: MMMU Pro 44.2%, OmniDocBench 1.5 0.290 edit distance, MATH-Vision 52.4%.

**Video understanding**: **NOT benchmarked on any variant's HF card.**
**Computer-use tasks**: **NOT benchmarked on any variant's HF card.**

The absence is loud. Gemma 4 is positioned as "text + image with video as a bonus" — Google didn't publish any video benchmarks at launch. This is a gap the study fills.

## Inference frameworks

**Primary (from card)**: HuggingFace Transformers

```bash
pip install -U transformers torch torchvision torchcodec librosa accelerate
```

- `torchcodec` is explicitly called out for video
- `librosa` is for audio (only E2B/E4B)
- API uses `AutoModelForMultimodalLM` (not `AutoModelForCausalLM`) for multimodal tasks
- Processor has `parse_response()` method to strip thinking-tag wrappers from output

**vLLM status**: **NOT mentioned on HF cards**. Alberto's `../vllm-kt` project has confirmed Gemma 4 26B MoE works in vLLM with TurboQuant (3.88× KV compression, 100% NIAH) on RTX 4090 — but this required transformers ≥ 5.5 and several manual fixes documented in that wiki. **vLLM support is community-maintained, not Google-endorsed.**

**Quantized variants**: 75 quantized builds available across llama.cpp, LM Studio, Jan, Ollama ecosystems.

## Hardware requirements (estimated)

| Variant | BF16 full | 4-bit quant | Fits RTX 4090 24GB | Fits H100 80GB |
|---|---:|---:|:---:|:---:|
| E2B (5.1B) | ~10 GB | ~3 GB | ✓ | ✓ |
| E4B (8B) | ~16 GB | ~5 GB | ✓ | ✓ |
| 26B A4B MoE (25.2B) | ~50 GB | ~15 GB | BF16 ✗ / 4-bit ✓ | ✓ |
| 31B dense (30.7B) | ~61 GB | ~18 GB | BF16 ✗ / 4-bit borderline | **H100 only** |

**For the study on H100**: all four variants fit. For a fair comparison across families, run **E4B + 26B MoE A4B + 31B dense** — skip E2B as too mobile-class, and the three remaining cover the open-source strength curve.

## Known limitations (from cards)

- Training cutoff January 2025 (doesn't know about 2026 software releases)
- Struggles with sarcasm, figurative language, subtle nuance
- Not a knowledge base — factual accuracy limited by training data
- **Multimodal order dependency**: images/audio must go **before** text in prompts
- Empty thinking tags appear when thinking mode is disabled (cosmetic, strippable via `parse_response()`)

## Connections

### Sources
- [Gemma 4 HF cards notes](../sources/gemma4-hf-cards.md) — raw fetch summary for all four variants

### Related entities
- [Molmo 2](molmo-2.md) — the open competitor (native video training, smaller family)
- [Gemini](gemini.md) — the closed frontier from the same org (Google DeepMind)
- [LiteLLM](litellm.md) — the transport layer used to call Gemma 4 via `hosted_vllm/` prefix in the study

### Concepts
- [Video tokenization](../concepts/video-tokenization.md) — how Gemma 4 allocates 70 soft tokens/frame and caps at 32 frames
- [HF transformers vs vLLM for video](../concepts/hf-vs-vllm-for-video.md) — **Gemma 4 video works on both** frameworks; HF transformers has `Gemma4VideoProcessor`, vLLM has `gemma4_mm.py` in code but not yet in the supported-models docs table
- [Structured output for VLM video](../concepts/structured-output-for-vlm-video.md) — **open question**: does vLLM structured output work on Gemma 4's video path? Undocumented; smoke test required. HF transformers path has no published guidance either.
- [Video-to-action schemas](../concepts/video-to-action-schemas.md) — the unified schema Gemma 4 is prompted to emit for the study

### Studies
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — tests Gemma 4-26B A4B MoE + Gemma 4-31B dense against Molmo 2 and Gemini

## Open questions for the study

1. **Which vision token budget should we use** for video — 70, 140, 280, 560, or 1120 per frame? Default is probably 280 for video per the card's guidance, but fine-grained UI element recognition might need 560+.
2. **Does the E-series 150M vision encoder meaningfully hurt quality** on computer-use video vs the 26B/31B's 550M encoder? Testable.
3. **How does the 60-second / 1 FPS hard cap** interact with longer computer-use clips? Most screen recordings are minutes, not seconds. Forced sampling or clip segmentation needed.
4. **Does the 26B A4B MoE + TurboQuant combo from vllm-kt still work** with the latest transformers? Known to work as of 2026-04-07.
5. **Does Gemma 4 understand screen-recording UI elements** (windows, buttons, menus) as well as it does general photographs? The vision encoder is trained on web imagery, so possibly yes, but needs verification.
6. **How does image-prompt-order-first dependency affect our prompt template?** We need to format `[video] [prompt text]`, not `[prompt text] [video]`.
