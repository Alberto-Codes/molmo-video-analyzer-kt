---
title: "Gemma 4 HF model cards"
type: source
tags: [gemma, gemma-4, google, model-card, source]
created: 2026-04-10
updated: 2026-04-10
source_type: model_card
authors: [Google DeepMind]
date: 2026-04-02
url: https://huggingface.co/google/gemma-4-26B-A4B-it
raw: ../../raw/gemma4-hf-cards.md
---

# Gemma 4 HF model cards

**Fetched 2026-04-10** — cards for `gemma-4-E2B-it`, `gemma-4-E4B-it`, `gemma-4-26B-A4B-it`, `gemma-4-31B-it`. All four variants are Apache 2.0.

## Summary

Google's open multimodal family, April 2026. Four variants spanning mobile to server. **Vision quality is not uniform** across the family — E-series use ~150M vision encoder; 26B/31B use ~550M. Audio only on E-series. Video is **frame-sequence processing, not native temporal**.

## Critical findings

1. **E2B/E4B have a fundamentally smaller vision tower** than 26B/31B (150M vs 550M). Don't assume uniform vision behavior.
2. **Video is capped at 60 seconds / 1 FPS** across all variants. Hard ceiling on clip length.
3. **Vision token budget is a dial**: 70, 140, 280, 560, 1120 tokens per image. Must be pinned for reproducible comparison.
4. **No video benchmarks** on any variant's card. No computer-use benchmarks either. Google positioned Gemma 4 as "text + image with video as bonus", not as a video-first model.
5. **vLLM support is community-maintained**, not Google-endorsed. The primary path is HF transformers.

## Size comparison table

| Variant | Params (total/active) | Layers | Context | Vision encoder | Audio | HW realistic |
|---|---|---:|---:|---:|:---:|---|
| E2B-it | 5.1B / 2.3B eff | 35 | 128K | 150M | ✓ | Laptop / 4090 |
| E4B-it | 8B / 4.5B eff | 42 | 128K | 150M | ✓ | Laptop / 4090 |
| 26B-A4B-it | 25.2B / 3.8B | 30 | 256K | 550M | ✗ | 4090 (quant) / H100 |
| 31B-it | 30.7B / 30.7B | 60 | 256K | 550M | ✗ | H100 only |

## Benchmark headline (26B A4B-it)

OmniDocBench 1.5 0.149 (low is good) • MATH-Vision 82.4% • MMMU Pro 73.8% • AIME 2026 88.3% • GPQA Diamond 82.3% • MMLU Pro 82.6% • LiveCodeBench v6 77.1% • Codeforces 1718 ELO

**Video understanding benchmarks: NONE.**
**Computer-use benchmarks: NONE.**

## Known gotchas

- **Multimodal order dependency**: images/audio must go BEFORE text in prompts
- **Thinking-tag output noise**: 26B/31B emit empty thinking tags when thinking is disabled; use `processor.parse_response()` to strip
- **Transformers compatibility**: requires recent transformers (≥ 5.5 per vllm-kt's Gemma 4 work)
- **Multiple quantized builds exist** but may not expose the vision tower correctly for every quant level

## Connections

- [Gemma 4 entity page](../entities/gemma-4.md)
- [Molmo 2](../entities/molmo-2.md) — the open competitor
- [Gemini](../entities/gemini.md) — Google's closed offering in the same domain
