---
title: "Study 1: Apples-to-Apples VLM Comparison"
type: study
tags: [deliverable, memo, study-1, apples-to-apples, comparison]
created: 2026-04-13
updated: 2026-04-13
status: complete
---

# Study 1: Apples-to-Apples VLM Comparison

## Question

How do open-source VLMs compare to closed-frontier models on computer-use video understanding when all models get the same protocol?

## Design

**Same protocol for all 5 models**: 60-second chunks, ~1 FPS, free-form text output, generic prompt, temperature 0. No per-model tuning. This isolates model capability from configuration optimization.

**Dataset**: 20 psai tasks → 48 chunks (10 browser + 10 desktop). Ground truth: timestamped event logs (clicks, key presses, scrolls).

**Judge**: Gemini 2.5 Pro, 5-axis rubric (1-5 per axis: app recognition, text reading, action accuracy, task understanding, hallucination absence), 3 samples at T=0.7, mean-aggregated.

**Hardware**: H100 80 GB (open models via vLLM, Gemini via Vertex AI).

## Results

| Model | Overall (1-5) | App Recog | Text Reading | Action Accuracy | Hallucination |
|---|---:|---:|---:|---:|---:|
| **Gemini 2.5 Pro** | **4.52** | 4.93 | 4.75 | 4.29 | 4.09 |
| Gemini 2.5 Flash | 4.15 | 4.90 | 4.43 | 3.67 | 3.45 |
| Gemma 4-31B dense | 3.82 | 4.70 | 3.85 | 3.28 | 3.45 |
| Gemma 4-26B A4B MoE | 3.67 | 4.63 | 3.58 | 3.05 | 3.50 |
| **Molmo 2-8B** | **2.02** | 3.98 | 1.87 | 1.18 | 1.21 |

## Key takeaways

1. **Clear three-tier structure**: closed frontier (4.1-4.5) > open frontier (3.7-3.8) > Molmo 2 (2.0). No model sits between tiers.

2. **Molmo 2's "beats Gemini on video" claim does not transfer to computer-use.** The paper tested natural-scene video tracking (sports, stock footage) with zero UI content in training. Domain transfer fails — 2.5 points below Gemini 2.5 Pro.

3. **Gemma 4 is the open frontier.** Both variants (26B MoE and 31B dense) score within 0.15 of each other and within 0.70 of Gemini 2.5 Pro. The 26B MoE is the cost-effective choice (3.8B active params, fits on 4090 at 4-bit).

4. **Text reading is the differentiator.** App recognition is packed (3.98-4.93 across all models). The spread is in text_reading (1.87-4.75) and action_accuracy (1.18-4.29). These depend on vision encoder resolution.

5. **The gap is worth ~$25/day in judge cost.** Gemini 2.5 Pro as a judge/scorer costs ~$25/day at our evaluation cadence. Open models eliminate this cost but at a quality tradeoff.

## Limitations

- Judge is Gemini 2.5 Pro — potential self-preference bias on Gemini targets (secondary judge not yet run)
- Molmo 2 ran at ~1 FPS (vLLM default), not its native 2 FPS
- Structured output skipped due to format-tax concerns (confirmed in smoke test)

## Full study page

[VLM computer-use comparison](vlm-computer-use-comparison.md)
