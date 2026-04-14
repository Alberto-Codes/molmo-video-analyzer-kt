---
title: "Study 2: Capability Ceiling and Configuration Optimization"
type: study
tags: [deliverable, memo, study-2, ceiling, optimization, gepa, hybrid-pipeline]
created: 2026-04-13
updated: 2026-04-13
status: complete
---

# Study 2: Capability Ceiling and Configuration Optimization

## Question

When each model is optimized — per-model prompts, temperature tuning, frame budgets, pipeline architecture — how high can open-source quality go? What is the actual ceiling, and what determines it?

## Design

Three phases, each building on the last:

**Phase A — Hand-written per-model prompts (H100, LLM-as-judge)**
Pre-registered hypothesis: per-model prompt engineering lifts scores by +0.3 to +0.8 points.

**Phase B — Evolutionary prompt optimization (RTX 4090, gepa-adk)**
GEPA genetic algorithm evolves prompts against a critic (llama3:8b rubric, then gemma3:27b reflector). 4 runs varying reflector model.

**Phase C — Full ablation (RTX 4090, programmatic scorer)**
Temperature sweep (4 values), prompt sweep (5 variants), frame budget sweep (3 values), model size comparison (4B vs 8B), hybrid pipeline (olmOCR + VLM), hallucination filtering (MARINE Option B). All scored deterministically against ground-truth event logs.

## Results

### Phase A: Hand-written prompts FAILED

| Model | Δ vs first pass | Interpretation |
|---|---:|---|
| Gemini 2.5 Pro | -0.442 | Prompt hurt quality |
| Gemma 4-26B A4B MoE | **-0.640** | MoE prompted into confabulation |
| Gemini 2.5 Flash | -0.177 | Slight regression |
| Gemma 4-31B dense | -0.092 | Flat (robust) |
| Molmo 2-8B | +0.033 | Flat |

**4 of 5 models scored WORSE.** Hand-writing per-model prompts is harder than it looks — over-specific structure triggers confabulation (Gemma 4 MoE) or penalizes grounded refusal (Gemini Pro).

### Phase B: GEPA evolution found real signal

| Run | Reflector | Valset Δ | Outcome |
|---|---|---:|---|
| 1 (llama3:8b) | Too weak | +0.225 | **False positive** — hallucinated worked examples |
| 2 (gpt-oss:20b) | Adequate | 0.000 | Overfit trainset, seed preserved |
| 3 (gemma3:27b) | Best local | +0.109 | **Real generalization** (down-train, up-val) |
| Full-scale (gemma3:27b-ctx16k) | Best local, 12/8 split | **+0.172** | Accepted iter 1: one-sentence addendum to forensic_v3 |

The winning mutation: add *"Focus on the task goal; avoid describing irrelevant UI elements or background details"* to the existing forensic_v3 prompt. One sentence, +17% valset improvement.

### Phase C: Full ablation (the definitive numbers)

**What matters (ranked by impact):**

| Lever | Effect on composite | Cost |
|---|---:|---|
| **Hybrid pipeline** (olmOCR + Gemma 4) | 0.091 → 0.431 (4.7×) | Pipeline complexity |
| **Temperature = 0** (Molmo 2) | 0.091 → 0.201 (2.2×) | Free |
| **Temperature = 0.7** (Gemma 4) | 0.300 → 0.379 (+26%) | Free |
| **Prompt** (app_focused vs default) | +0.05 to +0.12 | Free |
| **GEPA evolution** | +0.172 valset | 1 hour compute |
| **Model size** (4B vs 8B) | 4B wins by +0.030 | Save VRAM |
| **Frame budget** (4096 vs 8192) | 0.000 | Dead lever |
| **OCR grounding in prompt** | -0.190 | Makes it WORSE |

**What determines the ceiling:**

| Factor | Evidence |
|---|---|
| **Vision encoder resolution** | olmOCR at 1288px: 0.689 app recall. Gemma 4 at 550px: 0.445. Molmo 2 at 384px: 0.357. Linear relationship. |
| **NOT language model size** | Molmo 2-4B > 8B. Bigger LM hallucinates more from same visual input. |
| **NOT frame count** | 22 frames ≡ 45 frames. Encoder can't extract more from more of the same resolution. |
| **NOT prompt complexity** | 386-char `app_focused` ties 961-char forensic_v3-evolved. What to identify > how to format. |

## The hybrid pipeline architecture

```
Video (60s MP4)
  → Extract keyframes (1 FPS, sample every 5th → ~12 frames)
  → olmOCR FP8 reads all text (3s/frame, 1288px, 0.689 app recall)
  → Gemma 4-26B watches the video (20s/clip, 550px, 0.333 action recall)
  → Score independently: OCR for text quality, VLM for action quality
  → Composite: 0.431
```

**Do NOT merge the outputs via an LLM** (tested with llama3:8b merge: dropped from 0.431 to 0.194). Split-scoring is the correct architecture.

## Verdict

**The ceiling for open-source computer-use video understanding in April 2026 is 0.431 composite** using the hybrid olmOCR + Gemma 4 pipeline. Single-model ceiling is 0.379 (Gemma 4). The binding constraint is vision encoder resolution — 384-550px cannot reliably read 12px UI text on a 1920×1080 screen recording.

**The path past 0.431**: Qwen2.5-VL-7B in video mode (1288px encoder + native video, untested, needs H200) or a higher-resolution Gemma 4 variant (doesn't exist yet — [wishlist](../entities/gemma-4-wishlist.md)).

## Full study pages

- [Capability-ceiling study](vlm-computer-use-capability-ceiling.md) — pass 2 + pass 3 + GEPA evolution
- [Molmo 2 entity](../entities/molmo-2.md) — complete ablation tables
- [Gemma 4 entity](../entities/gemma-4.md) — sweep results + wishlist
- [olmOCR entity](../entities/olmocr.md) — hybrid pipeline validation
