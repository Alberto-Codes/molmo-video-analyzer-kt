---
title: "Molmo 2"
type: entity
tags: [molmo2, ai2, vlm, video, open-weights, pointing, tracking, siglip2, qwen3]
created: 2026-04-10
updated: 2026-04-10
sources: [molmo2-hf-card, molmo2-blog, molmo2-paper]
---

# Molmo 2

Ai2's open vision-language model family, released 2026. Native video input, explicit pointing/tracking grounding, and the claim — from the official blog — that the 8B variant **"beats proprietary systems like Gemini 3 Pro by a wide margin on video tracking"**. If that claim holds, Molmo 2 is the default open choice for computer-use video work.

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

## Video input

From the HF card and blog:

- **Recommended max FPS for tracking**: `max_fps=8`
- **Default FPS for video QA**: not explicitly stated (likely 1 FPS based on convention)
- **Token cost per frame**: **not disclosed** on the card — needs source code inspection or paper read
- **Max frames per request**: **not disclosed** — hard limit unclear, but bounded by `max_model_len / tokens_per_frame` in practice
- **Max video duration**: not stated as an absolute — shapes itself to available context

The sparse documentation on frame budgets is a real gap for reproducible comparison work. For a fair study we'll need to either measure token cost empirically (prompt with 1 frame, count tokens) or dig into the processor source.

```python
# From the HF card — minimal video inference example
dict(
    type="video",
    video="https://example.com/clip.mp4",
    max_fps=8,
)
```

## Pointing and tracking

Unique to Molmo 2 (vs Gemma 4 and Gemini) — the model produces **grounded outputs** with explicit 2D coordinates for identified objects. "Counting-by-pointing" is one of the headline capabilities. Multi-object tracking uses persistent IDs across frames.

For a computer-use video study, this means Molmo 2 can in principle **point at UI elements** as part of its description ("the user clicked the button at (432, 280)"). Gemma 4 and Gemini describe actions textually without coordinate grounding. This is a **differentiator**, not just a benchmark footnote, and the study should exercise it.

## Training data

From the blog:
- **9.19M videos** in the training corpus (vs 72.5M for Meta's PerceptionLM)
- **Nine new datasets** created specifically for Molmo 2 training
- **Molmo2-Cap**: 431,000 clip-level captions across 100,000+ unique videos
- Datasets available in the [Molmo 2 Data Collection](https://huggingface.co/collections/allenai/molmo2-data)

The "open data" story is stronger than typical open-weights releases — Ai2 publishes the training datasets, not just the checkpoints.

## Benchmarks reported

**15 academic benchmarks** (aggregate, from HF card):
| Model | Avg | Notes |
|---|---:|---|
| Gemini 2.5 Flash | **66.7** | closed baseline |
| GPT-5 mini | 65.0 | closed baseline |
| **Molmo 2-8B** | **63.1** | strongest open |
| Molmo 2-4B | 62.8 | efficient variant |
| Qwen3-VL-4B | 58.1 | open competitor |
| Molmo 2-7B | 59.7 | older Molmo 2 |
| InternVL3.5-4B | 53.4 | open competitor |

**Narrative claims from the blog** (no exact numbers extracted):
- Video tracking: **"beats proprietary systems like Gemini 3 Pro by a wide margin"**
- Image QA (11-benchmark average): 8B leads all open-weight models, "just behind GPT-5 and GPT-5 mini"
- Short-video QA: 8B posts "the best open-weight score"
- Human preference: 8B **"outperforms GPT-5 and Claude Sonnet 4.5"** on Ai2's eval
- Long-video QA: "larger proprietary systems maintain a clear lead"

**The Gemini 3 Pro claim is testable and is one of the headline questions this study should answer**. We'll measure it on computer-use video specifically (not general video) and see whether the claim generalizes to the screen-recording domain.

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

- [Molmo 2 HF card notes](../sources/molmo2-hf-card.md) — raw fetch summary
- [Molmo 2 blog post notes](../sources/molmo2-blog.md) — the release announcement claims
- [Video tokenization](../concepts/video-tokenization.md) — how VLMs convert frames to tokens (pending)
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — the comparison that's the reason this wiki exists (pending)
- [Gemma 4](gemma-4.md) — the open competitor
- [Gemini](gemini.md) — the closed frontier baseline

## Open questions for the study

1. **Does the "beats Gemini 3 Pro on video tracking" claim hold on computer-use video specifically?** That's a different domain than sports or scene understanding.
2. **What's the token cost per frame?** Need to measure empirically — the card doesn't say.
3. **What's the max frames per request for 4B vs 8B?** Probably differs with max_model_len.
4. **Does the pointing output format parse cleanly?** We need a parser if we want to use it for structured UI-element extraction in the study.
5. **Does Molmo 2's video QA actually use the audio track?** The card and blog are silent. If it's vision-only, that's a limitation vs Gemini (which processes both streams).
6. **How does the Qwen3 thinking-mode interact with video prompts?** Does the model think about the video before answering, and does that help or hurt accuracy?
