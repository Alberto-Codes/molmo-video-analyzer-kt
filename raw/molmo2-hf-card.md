# Molmo 2 HF model card notes

**Source**: https://huggingface.co/allenai/Molmo2-8B (Ai2), fetched 2026-04-10
**License**: Apache 2.0 (Ai2 Responsible Use Guidelines)

## Molmo 2 family

- **Molmo2-4B** — 62.8 on 15 academic benchmarks
- **Molmo2-7B** — 59.7 on 15 academic benchmarks (note: older, weaker than 4B)
- **Molmo2-8B** — 63.1 on 15 academic benchmarks, **canonical flagship**

The 8B is the current canonical version. It's the Ai2 lead statement on open VLMs.

## Architecture (Molmo2-8B)

- **Language model backbone**: Qwen3-8B
- **Vision encoder**: SigLIP 2
- **Not** a MoE
- Native video input path (single/multi-video QA, pointing, tracking)

## Modalities

- Image (single/multi)
- Video (single/multi) with pointing and tracking
- Mixed image-video understanding

## Video inference

- **Recommended frame rate**: `max_fps=8` (explicitly called out in docs for tracking)
- **Default FPS / max frames**: not explicitly stated in the card
- **Token cost per frame**: not disclosed in the card (need to check paper or code)

```python
# From the HF card — minimal video inference example
dict(
    type="video",
    video="https://storage.googleapis.com/oe-training-public/demo_videos/arena_basketball.mp4",
    max_fps=8,
)
```

## Benchmarks (reported on card)

15 academic benchmarks, avg score:
- **GPT-5 mini**: 65.0
- **Gemini 2.5 Flash**: 66.7
- **Molmo2-8B**: 63.1
- **Molmo2-4B**: 62.8
- **Molmo2-7B**: 59.7

Commentary: Molmo 2 is competitive on long-video benchmarks; **outperforms** on short videos and counting tasks. Gap to Gemini 2.5 Flash on aggregate is ~3.6 points (63.1 vs 66.7).

## Links

- Demo: https://playground.allenai.org/?model=molmo2-8b
- Paper: https://allenai.org/papers/molmo2
- Blog: https://allenai.org/blog/molmo2
- Original Molmo paper (1.x): https://arxiv.org/abs/2409.17146 (CVPR 2025 Best Paper Honorable Mention)

## Gaps in what the card tells us

1. **Token cost per frame** — unknown. Need to either read the paper or inspect the processor.
2. **Max frames per request** — not stated. For `--limit-mm-per-prompt` tuning, we need to know the ceiling.
3. **Vision tokenizer details** — SigLIP 2 is mentioned but not the image→token budget config.
4. **Native computer-use evaluation** — no benchmarks on screen recordings, UI understanding, or agent trajectories. Those are out-of-distribution for the 15 reported academic benchmarks.
5. **vLLM serving path** — not mentioned on the card. Molmo 2 via vLLM is known to work from Alberto's molmo-video-analyzer, but the card itself only shows HF transformers.

## Notes for this wiki

- The Molmo 2-8B Qwen3-8B backbone means it inherits Qwen3's thinking mode behavior — **`enable_thinking=false` must be passed** or the model burns output tokens on internal `<think>` sequences (same gotcha Alberto hit on Qwen3-4B in the vllm-kt 2026-04-07 validation).
- SigLIP 2 is a newer vision encoder than SigLIP (better on compositional tasks per Google's own evaluation).
- Ai2's "open data" claim is stronger than "open weights" — they publish training corpora too. Relevant if anyone wants to audit what the model has seen.
