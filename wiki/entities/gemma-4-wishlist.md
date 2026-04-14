---
title: "Gemma 4 — Feature Wishlist for Computer-Use Video"
type: entity
tags: [gemma-4, google, wishlist, feature-request, computer-use, vision-encoder, vllm]
created: 2026-04-13
updated: 2026-04-13
status: none-implemented
sources: [gui-vlm-landscape-research]
---

# Gemma 4 — Feature Wishlist for Computer-Use Video

Prioritized feature requests for Google based on empirical findings from the [ceiling study](../studies/vlm-computer-use-capability-ceiling.md) and the [hybrid pipeline experiments](olmocr.md#local-validation-results-2026-04-11-rtx-4090). **None of these exist today** — this is a forward-looking wishlist grounded in measured gaps.

> **Context**: Gemma 4-26B A4B is our best single-model VLM for computer-use video (0.379 composite). When paired with olmOCR in a hybrid pipeline, it reaches 0.431. Gemini 2.5 Pro scores 4.52/5 on the same task. The gap is closable — these requests target the specific bottlenecks we measured.

## 1. Higher-resolution vision encoder option

**Status**: NOT AVAILABLE

**The ask**: Ship a Gemma 4 variant with the vision encoder operating at 768px or 1024px native resolution, even if it means fewer frames per request.

**Why**: The 550M encoder is the best open-source one we tested, but at its current effective resolution it still can't reliably read 12px UI text (button labels, URLs, menu items). Our data: Gemma 4 alone gets 0.445 app keyword recall; olmOCR at 1288px gets 0.689 on the same clips. The 1.5× resolution gap explains the 1.5× recall gap. Google has internal encoders (PaLI-X, Gemini's) that operate at much higher resolution.

**Impact**: One high-res frame beats ten low-res frames for computer-use. This single change would likely close most of the gap between Gemma 4 alone and the hybrid pipeline.

## 2. Screen recording / UI data in training mix

**Status**: NOT AVAILABLE

**The ask**: Add a UI screenshot / screen recording subset to the next vision encoder training run. Even 1-2% of the training mix with annotated screenshots (window titles, button labels, menu items, form fields) would transform computer-use performance.

**Why**: The [SigLIP 2 entity page](../entities/siglip2.md) documents that the vision encoder training data has **zero UI or screen-capture content**. The encoder was trained on web imagery and photos. It recognizes natural objects but not UI widgets, scrollbars, dropdown menus, or browser chrome. Google has this data internally from Chrome and Android telemetry. The [ceiling study](../studies/vlm-computer-use-capability-ceiling.md) proved vision encoder training data is the binding constraint — not model size, not prompt engineering, not frame count.

**Impact**: Combined with #1, this would make Gemma 4 the first open-source VLM competitive with Gemini on computer-use tasks.

## 3. `frequency_penalty` support verification in vLLM

**Status**: NOT VERIFIED / LIKELY BROKEN

**The ask**: Verify that `frequency_penalty` and `repetition_penalty` work correctly in the Gemma 4 vLLM integration and fix any issues.

**Why**: We found that `frequency_penalty > 0` crashes vLLM with CUDA assertion errors on Qwen3-based models (Molmo 2). Gemma 4 uses a different architecture (hybrid attention with p-RoPE) and may or may not be affected — we couldn't test because Gemma 4 consumed all available VRAM. Repetition suppression is a critical lever for video description at low temperature (t=0 produces the best grounding but causes repetition loops without a penalty).

**Workaround today**: Prompt-side step-count limits ("max 15 steps, never repeat an action"). Works but is a hack.

## 4. Video token budget documentation + vLLM config knob

**Status**: NOT DOCUMENTED

**The ask**: Document the exact `mm_processor_kwargs` to control per-frame token budget in vLLM — e.g., `{"video": {"tokens_per_frame": 560}}`. Publish which values (70, 140, 280, 560, 1120) are valid for video mode and what the default is.

**Why**: The model card says the token budget is "a dial" with values 70-1120 per image, and recommends 560-1120 for "OCR, document parsing, fine-grained detail." But there's no documentation on: (a) what the default is for video frames, (b) how to override it via vLLM or HF transformers, (c) whether 560+ tokens/frame works in video mode or only in single-image mode. We ran all experiments at the (unknown) default, which is probably 280. The 560 and 1120 tiers — explicitly recommended for OCR tasks — were never tested because we couldn't find the config knob.

**Impact**: If 560 tokens/frame is accessible and works in video mode, it could significantly improve text reading without any model changes. This is a pure documentation gap.

## 5. Thinking channel bypass for latency-sensitive tasks

**Status**: NOT AVAILABLE

**The ask**: Provide a chat template variant or a generation flag that skips the `<|channel>thought<channel|>` reasoning phase. Or at minimum, document how many thinking tokens are generated so we can account for them in latency budgets.

**Why**: Gemma 4 [always thinks](gemma-4.md#chat-template-has-a-built-in-thinking-channel) when the chat template is applied — the reasoning phase is baked into the template itself. For description tasks where we want fast output (not deep multi-step reasoning), the thinking phase burns tokens and time with no measured quality gain. Per-token latency accounting is misleading because `completion_tokens` only counts the text channel — thinking tokens are invisible. A typical response probably has 500-1000 hidden thinking tokens before the visible output.

**Workaround today**: None without bypassing the chat template entirely (which degrades quality to base-model level).

## 6. Official vLLM support

**Status**: NOT AVAILABLE (requires manual workaround)

**The ask**: Coordinate with the vLLM team to ship Gemma 4 support in a vLLM release.

**Why**: Serving Gemma 4 on vLLM today requires building a custom container image with `pip install --upgrade transformers` (from 4.57.6 to 5.5.3), which creates a `vllm 0.19.0 requires transformers<5` dependency conflict. It works at runtime but is fragile and breaks on vLLM upgrades. Molmo 2, Qwen2.5-VL, and Llama 3.2 Vision all work out of the box with the standard `vllm/vllm-openai:latest` image. Gemma 4 is the only major open VLM that doesn't.

**Workaround today**: `podman build -t vllm-gemma4 - <<< 'FROM vllm/vllm-openai:latest\nRUN pip install --upgrade transformers'`

## 7. Open-source screen-OCR fine-tune

**Status**: NOT AVAILABLE

**The ask**: Release a Gemma 4 variant fine-tuned on document/screen OCR, similar to what Ai2 did with [olmOCR](olmocr.md) on Qwen2.5-VL.

**Why**: Our hybrid pipeline uses olmOCR (a Qwen2.5-VL fine-tune) for text reading and Gemma 4 for action understanding. If Google fine-tuned Gemma 4 on document/screen OCR data, it would collapse the entire two-model pipeline into a single model from a single vendor. The fine-tuning recipe is proven — olmOCR used SFT on 270K PDF pages + GRPO RL on 2K synthetic pages. Applying the same recipe to Gemma 4's larger encoder would likely produce better results than olmOCR (bigger encoder + better base model).

**Impact**: Single-model, single-vendor, single-container solution for computer-use video understanding. Would make the hybrid pipeline unnecessary.

## Priority ranking

| # | Request | Difficulty (est.) | Impact on our composite |
|---|---|---|---|
| **1+2** | Higher-res encoder + UI training data | High (training run) | 0.379 → ~0.55-0.65 (projected) |
| **4** | Video token budget documentation | Low (docs only) | Unknown — could be +0.05-0.15 if 560 tok/frame works |
| **6** | Official vLLM support | Medium (coordination) | Enables wider adoption |
| **7** | Screen-OCR fine-tune | Medium (fine-tune run) | 0.379 → ~0.50 (projected, matches hybrid) |
| **5** | Thinking bypass | Low (template change) | Latency improvement, not quality |
| **3** | frequency_penalty fix | Low (bug fix) | Enables repetition suppression at t=0 |

**The single biggest ask**: #1 + #2 together. Higher resolution encoder + UI training data would close most of the gap to Gemini 2.5 Pro on computer-use in one release.

## Connections

- [Gemma 4 entity](gemma-4.md) — current capabilities and test results
- [SigLIP 2 entity](siglip2.md) — Molmo 2's encoder, documents the zero-UI-data training gap
- [olmOCR entity](olmocr.md) — the Qwen2.5-VL fine-tune that demonstrates the screen-OCR recipe (#7)
- [Capability-ceiling study](../studies/vlm-computer-use-capability-ceiling.md) — the empirical data behind all these requests
- [Eval frameworks concept](../concepts/eval-frameworks.md) — how we'd measure improvement if these features shipped
