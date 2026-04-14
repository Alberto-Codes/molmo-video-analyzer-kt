---
title: "Gemma 4 — Model Evaluation Summary"
type: study
tags: [deliverable, memo, gemma-4, evaluation]
created: 2026-04-13
updated: 2026-04-13
status: complete
---

# Gemma 4 — Model Evaluation Summary

## What it is

Google's open-source VLM family (April 2026). 26B MoE (3.8B active) and 31B dense variants. 550M vision encoder — 3.7× larger than Molmo 2's 150M SigLIP 2. Apache 2.0. Built-in thinking channel (always reasons before answering).

## What we tested

| Dimension | Configurations |
|---|---|
| Variants | 26B A4B MoE (AWQ-4bit on 4090), 31B dense (H100 only, pass 1/2) |
| Temperature | 0.0, 0.3, 0.7 |
| Prompts | 3 variants (evolved_full, app_focused, minimal) |
| GEPA evolution | Blocked on 4090 (model uses 22 GB, no room for Ollama reflector) |
| Hybrid pipeline | olmOCR text + Gemma 4 actions (split-scored) |

## Results

### Apples-to-apples (Pass 1 — LLM-as-judge, 1-5 scale)

| Model | Overall | App Recog | Text Reading | Action Accuracy | Task Understanding | Hallucination Absence |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 2.5 Pro | **4.52** | 4.93 | 4.75 | 4.29 | 4.55 | 4.09 |
| Gemini 2.5 Flash | 4.15 | 4.90 | 4.43 | 3.67 | 4.32 | 3.45 |
| **Gemma 4-31B dense** | **3.82** | 4.70 | 3.85 | 3.28 | 3.82 | 3.45 |
| **Gemma 4-26B A4B MoE** | **3.67** | 4.63 | 3.58 | 3.05 | 3.60 | 3.50 |
| Molmo 2-8B | 2.02 | 3.98 | 1.87 | 1.18 | 1.66 | 1.21 |

**Open frontier tier.** Gemma 4-31B is 0.70 points below Gemini 2.5 Pro — closer to the closed frontier than to Molmo 2. The two Gemma 4 variants are within 0.15 points of each other; the 26B MoE is the cost-effective choice.

### Capability ceiling (Pass 2 — per-model optimized prompts)

| Model | Δ vs first pass | Notes |
|---|---:|---|
| Gemma 4-31B dense | **-0.092** | Robust. Within noise. |
| Gemma 4-26B A4B MoE | **-0.640** | Biggest drop in study. MoE prompted into confabulation mode. |

The 31B dense is prompt-robust. The 26B MoE is prompt-vulnerable — over-specific prompts trigger confabulation. Use the generic `app_focused` prompt, not long structured templates.

### Local ceiling study (Programmatic scorer, 0-1 scale)

| Config | App Recall | Action Recall | Halluc./clip | Composite |
|---|---:|---:|---:|---:|
| **Best: 26B A4B, t=0.7, app_focused (5 clips)** | **0.445** | 0.433 | **1.2** | **0.379** |
| 26B A4B, t=0.0, app_focused | 0.418 | 0.367 | 1.0 | 0.343 |
| 26B A4B, t=0.7, evolved_full | 0.421 | 0.433 | 3.2 | 0.271 |
| **olmOCR + Gemma 4 hybrid** | **0.689** | 0.333 | **1.6** | **0.431** |

## Key findings

1. **Temperature = 0.7 is optimal** (opposite of Molmo 2). The 550M encoder provides enough visual signal that diversity helps — the model makes better choices with sampling than greedy.
2. **71% fewer hallucinations than Molmo 2** (1.2/clip vs 4.2). The larger encoder resolves enough detail to make grounded claims.
3. **Best single-model VLM for computer-use** at 0.379 composite. 11% above Molmo 2's best (0.341).
4. **The hybrid pipeline lifts it further to 0.431** — olmOCR's 1288px resolution reads the text that Gemma 4's 550px encoder can't.
5. **MoE is prompt-vulnerable.** Long structured prompts triggered the biggest quality drop in the entire study (-0.640). Keep prompts short and direct.
6. **GEPA evolution blocked on 4090** — Gemma 4 AWQ at 0.85 util uses 22 GB, leaving no VRAM for Ollama reflector. Needs H100/H200.

## Verdict

**The VLM of choice for computer-use.** Best composite (0.379 single, 0.431 hybrid), lowest hallucination (1.2/clip), Apache 2.0. The gap to Gemini 2.5 Pro is real (3.67 vs 4.52 in the LLM-judge study) but Gemma 4 is the open-source frontier.

**For production deployment**: use the hybrid pipeline (olmOCR + Gemma 4) for triage. Sequential on 4090, simultaneous on H100/H200.

## What would change this

- Higher vision token budget (560 or 1120 tokens/frame) — undocumented config knob, could improve text reading without model changes ([wishlist item #4](../entities/gemma-4-wishlist.md))
- Official vLLM support without the custom transformers-upgrade container ([wishlist item #6](../entities/gemma-4-wishlist.md))
- Screen-OCR fine-tune on the 550M encoder — would potentially collapse the hybrid pipeline into a single model ([wishlist item #7](../entities/gemma-4-wishlist.md))
- Qwen2.5-VL-7B in video mode may surpass Gemma 4 entirely (untested, needs H200)
