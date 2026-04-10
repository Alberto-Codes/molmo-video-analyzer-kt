---
title: "Molmo 2 HF model cards"
type: source
tags: [molmo2, ai2, model-card, source]
created: 2026-04-10
updated: 2026-04-10
source_type: model_card
authors: [Allen Institute for AI (Ai2)]
date: 2026
url: https://huggingface.co/allenai/Molmo2-8B
raw: ../../raw/molmo2-hf-card.md
---

# Molmo 2 HF model cards

**Fetched 2026-04-10** — `allenai/Molmo2-8B` and `allenai/Molmo2-4B`. The 7B and 7B-D variants were not fetched (the D variant returned 401 gated-model on first attempt).

## Summary

Ai2's open vision-language family. License Apache 2.0 across the board. Canonical variant is **Molmo 2-8B** (Qwen3-8B backbone + SigLIP 2 vision tower), scoring 63.1 on 15 academic benchmarks. The 4B is only 0.3 points behind (62.8) and is the RTX-4090-friendly choice.

## Key data points

- **Backbones**: Qwen3-4B (Molmo 2-4B) and Qwen3-8B (Molmo 2-8B); Olmo-based for Molmo 2-O
- **Vision encoder**: SigLIP 2 `so400m-patch14-384` across the Qwen3-based variants
- **Modalities**: image + video + mixed
- **Video inference**: recommended `max_fps=8` for tracking; token-per-frame cost not disclosed
- **Pointing/tracking**: explicit coordinate grounding, unique capability vs Gemma 4 and Gemini
- **Training data**: 9.19M videos, Molmo2-Cap with 431K clip-level captions, open datasets

## Benchmark headline

15 academic benchmarks aggregate:
- Gemini 2.5 Flash: 66.7 (closed)
- GPT-5 mini: 65.0 (closed)
- **Molmo 2-8B: 63.1** (open leader)
- Molmo 2-4B: 62.8
- Qwen3-VL-4B: 58.1 (open competitor)
- Molmo 2-7B: 59.7 (older)

## Gaps in the card

- Token cost per video frame **not disclosed**
- Max frames per request **not stated**
- Vision tokenizer config (image → token count) **not detailed**
- No computer-use / screen-recording benchmarks

## Connections

- [Molmo 2 entity page](../entities/molmo-2.md)
- [Molmo 2 blog post notes](molmo2-blog.md) — complements the card
