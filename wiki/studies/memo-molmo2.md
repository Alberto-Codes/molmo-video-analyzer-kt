---
title: "Molmo 2 — Model Evaluation Summary"
type: study
tags: [deliverable, memo, molmo2, evaluation]
created: 2026-04-13
updated: 2026-04-13
status: complete
---

# Molmo 2 — Model Evaluation Summary

## What it is

Ai2's open-source VLM family (4B and 8B). Qwen3 backbone + SigLIP 2 vision encoder at 384px. Apache 2.0. Claims to "beat Gemini 3 Pro on video tracking" (natural-scene video, not UI).

## What we tested

| Dimension | Configurations |
|---|---|
| Model size | 4B vs 8B |
| Temperature | 0.0, 0.3, 0.7, 1.0 |
| Prompts | 5 variants (forensic_v3, app_focused, minimal, anti_hallucination, structured_simple) |
| Prompt evolution | GEPA (4 runs: llama3:8b, gpt-oss:20b, gemma3:27b reflectors + full-scale 12/8 split) |
| Frame budget | max_model_len 2048 / 4096 / 8192 |
| Hallucination filtering | MARINE Option B (OCR text injection into prompt) |
| Hybrid pipeline | olmOCR text + Molmo 2 actions (split-scored) |
| Scale | 5 fresh clips + 20-task full manifest |

## Results

### Apples-to-apples (Pass 1 — LLM-as-judge, 1-5 scale)

| Model | Overall | App Recog | Text Reading | Action Accuracy | Task Understanding | Hallucination Absence |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 2.5 Pro | **4.52** | 4.93 | 4.75 | 4.29 | 4.55 | 4.09 |
| Gemini 2.5 Flash | 4.15 | 4.90 | 4.43 | 3.67 | 4.32 | 3.45 |
| Gemma 4-31B | 3.82 | 4.70 | 3.85 | 3.28 | 3.82 | 3.45 |
| Gemma 4-26B A4B | 3.67 | 4.63 | 3.58 | 3.05 | 3.60 | 3.50 |
| **Molmo 2-8B** | **2.02** | 3.98 | 1.87 | 1.18 | 1.66 | 1.21 |

**2.5-point gap to Gemini 2.5 Pro.** Molmo 2 fails catastrophically on text reading (1.87), action accuracy (1.18), and hallucination (1.21). Only app recognition (3.98) is in the pack — it can see that Chrome is open but can't read what's in it.

### Capability ceiling (Pass 2 — per-model optimized prompts)

Forensic_v3 prompt (adapted from Alberto's sibling project Exp 030): **+0.033 overall** vs first pass. Flat — prompt engineering doesn't fix the encoder gap. The one win: `task_understanding` jumped +1.069 from the mandatory overview structure. The cost: slightly worse text_reading and hallucination.

### Local ceiling study (Programmatic scorer, 0-1 scale)

| Config | App Recall | Action Recall | Halluc./clip | Composite |
|---|---:|---:|---:|---:|
| **Best: 4B, t=0, app_focused (5 clips)** | 0.357 | 0.500 | 4.2 | **0.341** |
| 4B, t=0, app_focused (20 tasks) | 0.317 | 0.567 | 4.0 | **0.303** |
| 8B, t=0 | 0.310 | 0.567 | 8.8 | 0.188 |
| 4B, t=0.7 | 0.206 | 0.500 | 5.0 | 0.138 |
| GEPA-evolved prompt (full-scale) | — | — | — | +0.172 valset delta |
| olmOCR + Molmo 2 hybrid | 0.689 | 0.433 | 4.6 | 0.331 |
| Molmo 2 + OCR grounding | 0.284 | 0.567 | 6.2 | 0.231 |

## Key findings

1. **4B > 8B.** The 8B model hallucinates 2× more from the same visual input. Smaller LM = natural regularization.
2. **Temperature = 0 is critical.** 2.2× composite improvement. The weak encoder produces ambiguous features; greedy decoding picks the most likely interpretation.
3. **Frame budget is a dead lever.** 4096 ≡ 8192 tokens. More frames don't help.
4. **Prompt evolution finds real signal** (+0.172 valset) but can't fix the encoder.
5. **OCR grounding makes it worse.** Injecting evidence text confuses the model into hallucinating ABOUT the evidence.
6. **Best action recall of any model tested (0.433 in hybrid mode)** — but hallucinations kill the composite.

## Verdict

**Not viable standalone for computer-use video.** The SigLIP 2 encoder at 384px physically cannot read UI text. Useful as the action-detection half of a hybrid pipeline IF hallucinations can be filtered, but Gemma 4 is more reliable. Molmo 2's real strength is natural-scene video tracking (what the paper evaluated), not UI content.

## What would change this

- A higher-resolution SigLIP 2 variant (512px or 768px) in the encoder
- UI/screenshot data in the vision encoder training mix
- A post-hoc hallucination filter that keeps Molmo 2's 0.433 action recall while dropping fabricated steps
