---
title: "UI-TARS-1.5"
type: entity
tags: [ui-tars, bytedance, gui-agent, qwen2.5-vl, screen-understanding, open-weights, pipeline-candidate]
created: 2026-04-12
updated: 2026-04-12
sources: [gui-vlm-landscape-research]
---

# UI-TARS-1.5

**ByteDance Seed's GUI agent model.** A Qwen2.5-VL fine-tune specifically trained for screen understanding and GUI interaction. Does BOTH text reading (via inherited Qwen2.5-VL OCR backbone) AND action grounding in a single 7B model.

**HuggingFace**: [`ByteDance-Seed/UI-TARS-1.5-7B`](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B)
**License**: Apache 2.0
**Parameters**: 7B (8B class)
**Base**: Qwen2.5-VL-7B
**vLLM**: native support

## Why it matters

Our hybrid pipeline (olmOCR for text + Gemma 4 for actions) scored 0.431 composite — 14% above any single VLM. UI-TARS-1.5-7B is a **single model that could match or beat the hybrid** because it:

1. **Reads text** via the Qwen2.5-VL backbone (95.7% DocVQA, 864 OCRBench — same engine olmOCR uses)
2. **Understands GUI actions** via RL-enhanced reasoning (49.6% ScreenSpot-Pro, 94.2% ScreenSpot-V2)
3. **Operates at dynamic resolution** up to 1280px — 3.3× Molmo 2's 384² and comparable to olmOCR's 1288px
4. **Fits on a 4090** at ~16 GB BF16

If UI-TARS-1.5-7B scores > 0.431 on our 5 fresh psai clips with the programmatic scorer, it replaces the entire hybrid pipeline with a single model, one container, zero pipeline complexity.

## Benchmarks

| Benchmark | Score | Context |
|---|---:|---|
| **ScreenSpot-Pro** | **49.6%** | Professional high-res GUI grounding (7B SOTA) |
| ScreenSpot-V2 | 94.2% | General GUI element grounding |
| OSWorld | 27.5% (7B) / 42.5% (full) | OS-level computer tasks |
| AndroidWorld | 64.2% | Mobile GUI tasks |
| WebVoyager | 84.8% | Web navigation |
| WindowsAgentArena | 42.1% | Windows desktop tasks |

For comparison, generalist VLMs like GPT-4o score **<2%** on ScreenSpot-Pro. This is a purpose-built model, not a generalist.

## Architecture

- Qwen2.5-VL base with RL-enhanced reasoning (thinks before acting)
- Dynamic resolution: variable aspect ratio, up to ~1280px
- Images only (no native video) — but can process video as keyframe sequences
- VRAM: ~16 GB BF16, ~8 GB INT4

## Comparison to our pipeline

| Approach | App Recall | Action | Halluc. | Composite | Models | VRAM |
|---|---:|---:|---:|---:|---:|---:|
| olmOCR + Gemma 4 hybrid | 0.689 | 0.333 | 1.6 | 0.431 | 2 (sequential) | 22 GB peak |
| UI-TARS-1.5-7B (projected) | ~0.7? | ~0.5? | ~1? | ~0.5? | **1** | **16 GB** |

Projected scores are speculative — need to actually test on the same 5 psai clips. But the benchmarks suggest it should be competitive or better.

## Related models in the same space

| Model | Size | ScreenSpot-Pro | License | Notes |
|---|---:|---:|---|---|
| **Qwen3-VL-32B** | 32B | 61.8% | Apache 2.0 | Best open model, needs H100 |
| **UI-TARS-1.5-7B** | 7B | 49.6% | Apache 2.0 | Best 7B, fits 4090 |
| **GUI-Actor-7B** | 7B | 47.7% | MIT | Coordinate-free grounding |
| OmniParser V2 | pipeline | 39.5% | MIT | YOLO + Florence-2 preprocessing |
| UGround-V1-7B | 7B | 31.1% | Apache 2.0 | Largest training corpus |

## Connections

- [olmOCR](olmocr.md) — shares the Qwen2.5-VL OCR backbone. UI-TARS adds GUI grounding on top.
- [Gemma 4](gemma-4.md) — the current VLM half of the hybrid pipeline. UI-TARS could replace both olmOCR and Gemma 4.
- [Molmo 2](molmo-2.md) — the model UI-TARS was NOT built to replace (Molmo uses SigLIP 2, different architecture entirely), but it solves the same task much better.
- [Capability-ceiling study](../studies/vlm-computer-use-capability-ceiling.md) — UI-TARS is the natural next experiment.
- [H100 runbook](../runbooks/12-h100-pass3-evolution.md) — add UI-TARS-1.5-7B as a workstream.

## Local test results (2026-04-12, RTX 4090)

Tested on the same 5 fresh psai clips as all other models, processed as keyframes (5 per clip, one image at a time), scored by the programmatic scorer.

| Method | App Recall | Action Recall | Halluc. | Composite |
|---|---:|---:|---:|---:|
| olmOCR + Gemma 4 hybrid | 0.689 | 0.333 | 1.6 | **0.431** |
| Molmo 2-4B VLM only | 0.357 | 0.500 | 4.2 | 0.341 |
| **UI-TARS-1.5-7B (keyframes)** | **0.539** | 0.067 | **26.2** | **0.000** |

**UI-TARS failed catastrophically on description tasks.** Good app recall (0.539 — reads text well via Qwen2.5-VL backbone) but 26.2 hallucinations per clip and near-zero action recall.

**Root cause: UI-TARS is an AGENT model, not a DESCRIPTION model.** ScreenSpot-Pro measures "can you find this UI element to click?" — our task is "describe what the user did in this recording." Different task entirely. When asked to describe a screenshot, UI-TARS:
- Fabricates recording-tool context ("OBS Studio recording session", "Zoom Workplace")
- Invents user intent ("preparing to record", "trying to access a webpage")
- Over-generates quoted text from the screen, much of which gets classified as hallucinated names by the scorer
- Cannot describe temporal actions (clicks, scrolls, typing) from a single frame

**Lesson: GUI agent benchmarks (ScreenSpot-Pro, OSWorld, WebVoyager) do NOT predict performance on screen recording description.** They measure element localization and action execution, not observation and narration. The hybrid olmOCR + Gemma 4 pipeline remains the best approach for description tasks.

## Open questions (revised after testing)

1. ✅ ~~How does UI-TARS score on our scorer?~~ **0.000 composite. Failed.** Agent model, wrong task.
2. ~~Does it handle video?~~ Moot — it fails on individual frames too. The issue is task mismatch, not modality.
3. **Could UI-TARS be useful in a DIFFERENT role?** Instead of description, use it for **element grounding** — given a VLM's description like "user clicks the Search button", have UI-TARS verify whether a "Search" button actually exists on the frame. This is its actual strength (ScreenSpot-Pro 49.6%). It becomes a **hallucination verifier** rather than a description generator.
4. **UI-TARS-2 weights still not public.** The architecture improvements (better reasoning) might address the description gap, but the fundamental task mismatch would remain.
