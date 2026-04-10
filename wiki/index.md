# Index

Central catalog of all wiki pages. Read this first when querying.

## Overview

- [Overview](overview.md) — Study goal, status, open questions

## Studies

_(pending — the VLM computer-use comparison will live here)_

## Entities

- [Molmo 2](entities/molmo-2.md) — Ai2's open VLM family. Qwen3 + SigLIP 2. 4B/7B/8B/7B-O variants. Paper arXiv:2601.10611 confirms 81 tok/frame, 2 FPS default, 128/384 max frames. **Tested against Gemini 3 Pro (now discontinued), not 3.1 Pro.** All video training is natural-scene — no computer-use coverage.
- [Gemma 4](entities/gemma-4.md) — Google's open family. E2B/E4B (150M vision, audio) vs 26B MoE / 31B dense (550M vision, no audio). Video capped at 32 frames / 60s / 70 tok/frame.
- [Gemini](entities/gemini.md) — Closed frontier. 2.5 Flash/Pro (GA), 3.1 Pro/Flash (preview). **Gemini 3 Pro discontinued 2026-03-26.** Vertex AI + AI Studio surfaces. Cost math: 30-clip study ~$0.30 on 2.5 Flash, ~$1.20 on 3.1 Pro.

## Sources

- [Molmo 2 HF cards](sources/molmo2-hf-card.md) — `allenai/Molmo2-8B`, `allenai/Molmo2-4B`
- [Molmo 2 blog post](sources/molmo2-blog.md) — Ai2 release announcement with the Gemini 3 Pro claim
- [Molmo 2 paper (arXiv:2601.10611)](sources/molmo2-paper.md) — full methodology, exact video tracking numbers, SAM 2 evaluation pipeline, SlowFast inference strategy
- [Gemma 4 HF cards](sources/gemma4-hf-cards.md) — all four variants (E2B, E4B, 26B A4B MoE, 31B dense)
- [Gemini video API docs](sources/gemini-video-api-docs.md) — AI Studio + Vertex AI surfaces

## Concepts

- [Video tokenization across VLMs](concepts/video-tokenization.md) — cross-model frame budgets and sampling rates. Molmo 2 runs at 2× the default FPS of Gemini/Gemma; apples-to-apples strategies.
- [HF transformers vs vLLM for video](concepts/hf-vs-vllm-for-video.md) — decoder backend differences (torchcodec vs cv2), model coverage asymmetry, `--limit-mm-per-prompt` / `--media-io-kwargs` syntax, decoder-equalization strategy.

## Runbooks

_(pending — direnv + GCP setup, pod bootstrap, study execution)_
