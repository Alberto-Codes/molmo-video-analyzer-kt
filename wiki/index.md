# Index

Central catalog of all wiki pages. Read this first when querying.

## Overview

- [Overview](overview.md) — Study goal, status, open questions

## Studies

_(pending — the VLM computer-use comparison will live here)_

## Entities

- [Molmo 2](entities/molmo-2.md) — Ai2's open VLM family. Qwen3 + SigLIP 2. 4B/7B/8B/7B-O variants. **Claims to beat Gemini 3 Pro on video tracking.** Native pointing/tracking grounding.
- [Gemma 4](entities/gemma-4.md) — Google's open family. E2B/E4B (150M vision, audio) vs 26B MoE / 31B dense (550M vision, no audio). Video as frame sequences, max 60s at 1 FPS.
- [Gemini](entities/gemini.md) — Closed frontier. 2.5 Flash/Pro (GA), 3.1 Pro/Flash (preview). Vertex AI and AI Studio surfaces. Video + audio stream processing.

## Sources

- [Molmo 2 HF cards](sources/molmo2-hf-card.md) — `allenai/Molmo2-8B`, `allenai/Molmo2-4B`
- [Molmo 2 blog post](sources/molmo2-blog.md) — Ai2 release announcement with the Gemini 3 Pro claim
- [Gemma 4 HF cards](sources/gemma4-hf-cards.md) — all four variants (E2B, E4B, 26B A4B MoE, 31B dense)
- [Gemini video API docs](sources/gemini-video-api-docs.md) — AI Studio + Vertex AI surfaces

## Concepts

_(pending — image-vs-video tokenization, frame budgets, evaluation methodology, LLM-as-judge)_

## Runbooks

_(pending — direnv + GCP setup, pod bootstrap, study execution, result collection)_
