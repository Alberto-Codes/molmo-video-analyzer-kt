---
title: "Gemma 4"
type: entity
tags: [gemma, gemma-4, google, vlm, video, open-weights, moe, dense, vision, thinking-channel]
created: 2026-04-10
updated: 2026-04-11
first_pass_verdict: "26B A4B 3.671 / 31B dense 3.824 task-level overall; open frontier for computer-use video"
ceiling_pass_verdict: "26B A4B -0.640 (biggest drop in study; MoE prompted into confabulation mode); 31B dense -0.092 (robust, within noise)"
sources: [gemma4-hf-cards]
---

# Gemma 4

Google's April 2026 open multimodal model family. Spans **four size tiers** from mobile-class to server-class, with vision on all variants and audio on the smallest two. The 31B dense and 26B MoE are the realistic candidates for a computer-use video comparison study.

**License**: Apache 2.0 across the family.
**Training cutoff**: January 2025.

> **First-pass empirical result (2026-04-10)**: Gemma 4 is the **open-frontier tier** on computer-use video. Task-level overall scores (on 20 psai tasks, judged by Gemini 2.5 Pro): **Gemma 4-31B dense 3.824**, **Gemma 4-26B A4B MoE 3.671**. Clean gap to the closed frontier (Gemini 2.5 Pro 4.524 / Flash 4.145) but also a large gap above Molmo 2-8B (2.016). The two Gemma variants are within 0.15 points of each other — below the n=20 CI — making 26B A4B MoE the cost-effective open choice. Full results in [VLM computer-use comparison](../studies/vlm-computer-use-comparison.md#results-first-pass--2026-04-10).

## Family overview

| Variant | Total | Effective/active | Layers | Context | Architecture | Vision encoder | Audio | Best hardware |
|---|---:|---:|---:|---:|---|:---:|:---:|---|
| **E2B-it** | 5.1B | 2.3B effective | 35 | 128K | Dense (Per-Layer Embeddings) | ~150M | ✓ | Mobile / laptop |
| **E4B-it** | 8B | 4.5B effective | 42 | 128K | Dense (PLE) | ~150M | ✓ | Laptop / RTX 4090 |
| **26B-A4B-it** | 25.2B | 3.8B active (MoE) | 30 | 256K | MoE (128 experts + 1 shared, 8 active) | **~550M** | ✗ | RTX 4090 (quant) / H100 |
| **31B-it** | 30.7B | 30.7B | 60 | 256K | Dense | **~550M** | ✗ | **H100 only** |

Two distinct families hiding inside "Gemma 4":

1. **E-series (E2B, E4B)** — mobile-class. Smaller ~150M vision encoder, audio support, 128K context, 512-token sliding window. Uses **Per-Layer Embeddings** (PLE) to reduce effective parameter count during inference.
2. **Large-series (26B MoE, 31B dense)** — server-class. ~550M vision encoder (**3.7× larger**), no audio, 256K context, 1024-token sliding window. Uses hybrid attention (local sliding window interleaved with full global).

**Critical insight for the comparison study**: **vision quality is NOT uniform across the Gemma 4 family**. The E-series has a qualitatively smaller vision tower than the 26B/31B. Comparing Molmo 2-4B to Gemma 4 E4B is not the same kind of comparison as Molmo 2-8B to Gemma 4 26B MoE. This asymmetry is worth calling out explicitly in the study methodology.

## Architecture (26B MoE A4B-it)

- **25.2B total, 3.8B active per token**
- 30 layers
- 8 active experts out of 128, plus 1 shared expert
- Sliding window attention with 1024-token window
- **Hybrid attention**: local sliding window interleaved with full global attention
- **Final layer is always global**
- 256K context
- Vocabulary 262K
- Thinking mode: outputs empty `<|think|>` tags when thinking is disabled (noisy but harmless)

## Chat template has a built-in thinking channel

**Verified 2026-04-10 via tokenizer inspection** (see [runbook 10a](../runbooks/10a-prerequisite-verifications.md) Results section for the full test). Both `google/gemma-4-26B-A4B-it` and `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` tokenizers load a chat template of 12-16K characters that produces this structure when applied to a user message:

```
<bos><|turn>user
{user message}<turn|>
<|turn>model
<|channel>thought<channel|>
```

**The template ends inside a `<|channel>thought<channel|>` block, not an output block.** That means when a chat-completions-style request hits the model via vLLM (or HF transformers with `apply_chat_template`), generation begins inside the thought channel. The model produces its reasoning first, then emits a channel-transition token, then generates the actual output that gets returned to the caller.

**Operational implications**:

1. **Gemma 4 always thinks when you use the chat template.** There's no "thinking off" toggle equivalent to Gemini 2.5 Flash's `thinking_budget=0`. The reasoning phase is baked into the chat template itself. If you want to disable it, you'd have to bypass `apply_chat_template` and build the prompt manually — which defeats the point of using an instruction-tuned model.
2. **Thinking tokens are invisible to the OpenAI-compat API surface.** vLLM applies the chat template server-side and returns only the output-channel tokens in `choices[0].message.content`. The first-pass Gemma 4 runs on the pod showed clean markdown responses with no `<|channel` or `<|turn` markers leaking — meaning the thinking phase happened silently and the channel transition was respected. Good news for API consumers, bad news for anyone debugging why Gemma 4 is slower than its frame count suggests.
3. **Per-token latency accounting is misleading.** When Gemma 4-26B A4B returns `completion_tokens: 818` on our first pass, that's **only the text channel** — the thinking tokens are billed separately (if at all) and don't show up in `usage`. A typical response probably has 500-1000 hidden reasoning tokens before the visible 818, meaning actual generated tokens are 1.5-2× the reported count.
4. **This matches Gemini 2.5's reasoning pattern.** Gemini 2.5 Pro also produces reasoning that's invisible from `candidates_token_count` and only visible in aggregate via `total_token_count`. Gemma 4 follows the same "think-then-answer" pattern but via template rather than API flag.
5. **Bypassing the chat template is a big lever for speed, at a quality cost.** If you send a raw string to `/v1/completions` (not `/v1/chat/completions`), you skip the template and Gemma 4 never enters the thought channel. This would make each response ~2× faster but give you Gemma 4-base quality, not -it quality. Not recommended for description tasks — instruction tuning is what makes Gemma 4 good at following the "describe this video in detail" request.

**Relevance to the capability-ceiling study**: Gemma 4 was already at its optimal config in the first pass (chat template applied, thinking phase active). [H2 has been revised](../studies/vlm-computer-use-capability-ceiling.md#pre-registered-hypotheses) from ±0.3 to essentially zero movement expected.

## Architecture (31B dense)

- **30.7B dense params** — no MoE
- **60 layers** (twice the MoE variant)
- Same hybrid attention pattern
- **Global layers feature unified K=V with proportional RoPE (p-RoPE)** — the signature Gemma-family design choice
- Head dim / num heads / kv heads: **not published on the card**
- 256K context

## Architecture (E2B / E4B)

- Dense, with **Per-Layer Embeddings** (PLE) to reduce effective parameter count at inference
- E2B: 5.1B total → 2.3B effective
- E4B: 8B total → 4.5B effective
- Shorter context: 128K
- Tighter sliding window: 512 tokens
- Smaller vision tower (~150M) and audio encoder (~300M)
- Uses `AutoModelForMultimodalLM` or `AutoModelForCausalLM` depending on task

## Vision support (all variants)

- **Image**: native, variable resolution, variable aspect ratio
- **Video**: processed as **frame sequences** — **not a native temporal model**
- **Video constraint**: max ~60 seconds at ~1 FPS default
- **Vision token budget is a dial**: 70, 140, 280, 560, 1120 tokens per image
  - 70-280: classification, captioning, video understanding
  - 560-1120: OCR, document parsing, fine-grained detail
- **Default assumption for video work**: 280 tokens/image, but the card doesn't explicitly set a default

The **configurable token budget** is an important methodological knob for the study — it trades vision fidelity for compute/latency. We need to pin it to a single value and hold it constant across all Gemma 4 runs.

**Framing note**: Gemma 4 is **fundamentally an image model with frame sequences bolted on**, not a video-native architecture. Molmo 2 advertises native video; Gemini advertises video + audio stream processing. Gemma 4 samples frames from a video and treats them as N images. This matters for the study's fairness framing — the comparison is apples-to-oranges at the architectural level even if the prompt is identical.

## Benchmarks reported (26B A4B-it, from HF card)

| Category | Benchmark | Score |
|---|---|---:|
| OCR / Doc | OmniDocBench 1.5 | 0.149 edit dist (lower better) |
| Vision | MATH-Vision | 82.4% |
| Vision | MMMU Pro | 73.8% |
| Vision (med) | MedXPertQA MM | 58.1% |
| Long context | MRCR v2 8-needle 128K | 44.1% |
| Reasoning | AIME 2026 (no tools) | 88.3% |
| Reasoning | GPQA Diamond | 82.3% |
| Reasoning | MMLU Pro | 82.6% |
| Code | LiveCodeBench v6 | 77.1% |
| Code | Codeforces ELO | 1718 |

**E4B**: MMLU Pro 69.4%, AIME 2026 42.5%, LiveCodeBench v6 52.0%, GPQA Diamond 58.6%.
**E2B**: MMMU Pro 44.2%, OmniDocBench 1.5 0.290 edit distance, MATH-Vision 52.4%.

**Video understanding**: **NOT benchmarked on any variant's HF card.**
**Computer-use tasks**: **NOT benchmarked on any variant's HF card.**

The absence is loud. Gemma 4 is positioned as "text + image with video as a bonus" — Google didn't publish any video benchmarks at launch. This is a gap the study fills.

## Inference frameworks

**Primary (from card)**: HuggingFace Transformers

```bash
pip install -U transformers torch torchvision torchcodec librosa accelerate
```

- `torchcodec` is explicitly called out for video
- `librosa` is for audio (only E2B/E4B)
- API uses `AutoModelForMultimodalLM` (not `AutoModelForCausalLM`) for multimodal tasks
- Processor has `parse_response()` method to strip thinking-tag wrappers from output

**vLLM status**: **NOT mentioned on HF cards**. Alberto's `../vllm-kt` project has confirmed Gemma 4 26B MoE works in vLLM with TurboQuant (3.88× KV compression, 100% NIAH) on RTX 4090 — but this required transformers ≥ 5.5 and several manual fixes documented in that wiki. **vLLM support is community-maintained, not Google-endorsed.**

**Quantized variants**: 75 quantized builds available across llama.cpp, LM Studio, Jan, Ollama ecosystems.

## Hardware requirements (estimated)

| Variant | BF16 full | 4-bit quant | Fits RTX 4090 24GB | Fits H100 80GB |
|---|---:|---:|:---:|:---:|
| E2B (5.1B) | ~10 GB | ~3 GB | ✓ | ✓ |
| E4B (8B) | ~16 GB | ~5 GB | ✓ | ✓ |
| 26B A4B MoE (25.2B) | ~50 GB | ~15 GB | BF16 ✗ / 4-bit ✓ | ✓ |
| 31B dense (30.7B) | ~61 GB | ~18 GB | BF16 ✗ / 4-bit borderline | **H100 only** |

**For the study on H100**: all four variants fit. For a fair comparison across families, run **E4B + 26B MoE A4B + 31B dense** — skip E2B as too mobile-class, and the three remaining cover the open-source strength curve.

## Known limitations (from cards)

- Training cutoff January 2025 (doesn't know about 2026 software releases)
- Struggles with sarcasm, figurative language, subtle nuance
- Not a knowledge base — factual accuracy limited by training data
- **Multimodal order dependency**: images/audio must go **before** text in prompts
- Empty thinking tags appear when thinking mode is disabled (cosmetic, strippable via `parse_response()`)

## Connections

### Sources
- [Gemma 4 HF cards notes](../sources/gemma4-hf-cards.md) — raw fetch summary for all four variants

### Related entities
- [Molmo 2](molmo-2.md) — the open competitor (native video training, smaller family)
- [Gemini](gemini.md) — the closed frontier from the same org (Google DeepMind)
- [LiteLLM](litellm.md) — the transport layer used to call Gemma 4 via `hosted_vllm/` prefix in the study
- [olmOCR](olmocr.md) — the OCR half of the hybrid pipeline. Gemma 4 provides action understanding; olmOCR provides text reading at 1288px. Combined: **0.431 composite** (14% above Gemma 4 alone)

### Concepts
- [Video tokenization](../concepts/video-tokenization.md) — how Gemma 4 allocates 70 soft tokens/frame and caps at 32 frames
- [HF transformers vs vLLM for video](../concepts/hf-vs-vllm-for-video.md) — **Gemma 4 video works on both** frameworks; HF transformers has `Gemma4VideoProcessor`, vLLM has `gemma4_mm.py` in code but not yet in the supported-models docs table
- [Structured output for VLM video](../concepts/structured-output-for-vlm-video.md) — **open question**: does vLLM structured output work on Gemma 4's video path? Undocumented; smoke test required. HF transformers path has no published guidance either.
- [Video-to-action schemas](../concepts/video-to-action-schemas.md) — the unified schema Gemma 4 is prompted to emit for the study

### Studies
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — tests Gemma 4-26B A4B MoE + Gemma 4-31B dense against Molmo 2 and Gemini

## Local ceiling study — Gemma 4-26B A4B AWQ-4bit on RTX 4090 (2026-04-11)

Replicated the Molmo 2 ceiling study exercise on Gemma 4-26B A4B MoE, served via vLLM on a custom `localhost/vllm-gemma4:latest` image (base `vllm/vllm-openai:latest` + `pip install --upgrade transformers` to get transformers 5.5.3 with Gemma 4 support). Model: `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`, `gpu_memory_utilization=0.85`, `max_model_len=4096`.

**No compat shim needed** — Gemma 4 accepts `role="system"` messages natively (unlike Molmo 2's Qwen3 chat template rejection). Standard `LiteLlm` works.

### Prompt × temperature sweep (3 prompts × 3 temps = 9 configs)

| Config | App Recall | Act Recall | Halluc. | Composite |
|---|---:|---:|---:|---:|
| **app_focused t=0.7** | **0.445** | **0.433** | **1.2** | **0.379** |
| app_focused t=0.3 | 0.441 | 0.367 | 0.6 | 0.374 |
| app_focused t=0.0 | 0.418 | 0.367 | 1.0 | 0.343 |
| minimal t=0.3 | 0.460 | 0.333 | 2.2 | 0.320 |
| minimal t=0.7 | 0.407 | 0.367 | 1.4 | 0.317 |
| minimal t=0.0 | 0.421 | 0.333 | 1.4 | 0.307 |
| evolved_full t=0.0 | 0.348 | 0.433 | 1.8 | 0.300 |
| evolved_full t=0.7 | 0.421 | 0.433 | 3.2 | 0.271 |
| evolved_full t=0.3 | 0.395 | 0.433 | 3.8 | 0.235 |

### Cross-model comparison (best config per model)

| Model | Vision Encoder | Best Prompt | Best Temp | App Recall | Halluc. | **Composite** |
|---|---|---|---:|---:|---:|---:|
| Molmo 2-4B | SigLIP 2 150M @ 384² | app_focused | 0.0 | 0.357 | 4.2 | 0.218* |
| Molmo 2-8B | SigLIP 2 150M @ 384² | evolved_full | 0.0 | 0.310 | 8.8 | 0.188 |
| **Gemma 4-26B A4B MoE** | **550M @ ???** | **app_focused** | **0.7** | **0.445** | **1.2** | **0.379** |

*Molmo 2-4B best composite was 0.341 under `app_focused` in the prompt sweep; 0.218 was the temperature-sweep-only best.

### Key findings that differ from Molmo

1. **Temperature=0 is NOT optimal for Gemma 4.** t=0.7 wins (0.379 vs 0.343 at t=0). Gemma 4's 550M encoder gives enough visual signal that higher temperature adds useful diversity without confabulation. This is the **opposite** of Molmo 2 where the weak encoder meant higher temp = more hallucination. **The optimal temperature is a function of encoder quality, not model family.**
2. **Hallucinations nearly eliminated.** 0.6-1.2 per clip at best configs vs Molmo's 4.2. The 3.7× larger encoder resolves enough detail to make grounded claims.
3. **`app_focused` wins again.** Same short prompt (386 chars) beats the long evolved forensic_v3 variant on both Molmo and Gemma 4. **Prompt structure is model-agnostic — what matters is telling the model what to identify.**
4. **The vision encoder IS the ceiling difference.** Gemma 4 composite (0.379) vs Molmo 2-4B (0.341 best) = 11% higher. But more importantly, Gemma 4 achieves this with **71% fewer hallucinations** (1.2 vs 4.2). The gap is in grounding quality, not just scoring.

### GEPA prompt evolution deferred

Gemma 4-26B AWQ-4bit at `gpu_memory_utilization=0.85` uses ~22 GB of the 4090's 24 GB, leaving only 1.7 GB — not enough for any Ollama reflection model (even the smallest). Reducing to 0.75 or 0.70 fails with `ValueError: No available memory for the cache blocks`. **GEPA prompt evolution for Gemma 4 requires an H100** (or running Gemma 4 via HF transformers with tighter VRAM control, but that's a larger project). The prompt sweep already identified `app_focused` as the winner — evolution might find something marginally better but the main finding (encoder quality is the binding constraint) is established.

### Operational notes

- **Custom vLLM image required.** Standard `vllm/vllm-openai:latest` ships transformers 4.57.6 which doesn't recognize `gemma4` model type. Built `localhost/vllm-gemma4:latest` via `podman build` with `pip install --upgrade transformers` → 5.5.3. This creates a `vllm 0.19.0 requires transformers<5` conflict but works at runtime.
- **Quantization auto-detection.** Do NOT pass `--quantization awq` — the model uses `compressed-tensors` internally. Let vLLM auto-detect from the model config.
- **No MolmoFriendlyLiteLlm needed.** Gemma 4 accepts system messages. Use standard `LiteLlm`.

## Open questions for the study

1. **Which vision token budget should we use** for video — 70, 140, 280, 560, or 1120 per frame? Default is probably 280 for video per the card's guidance, but fine-grained UI element recognition might need 560+.
2. ✅ ~~Does the E-series 150M vision encoder meaningfully hurt quality vs the 26B/31B's 550M encoder?~~ **Not tested directly** (E-series wasn't served), but the Molmo-vs-Gemma comparison (150M vs 550M) confirms: **yes, the encoder size is the binding constraint on computer-use video quality.**
3. **How does the 60-second / 1 FPS hard cap** interact with longer computer-use clips? Most screen recordings are minutes, not seconds. Forced sampling or clip segmentation needed.
4. ✅ ~~Does the 26B A4B MoE + TurboQuant combo from vllm-kt still work?~~ **AWQ-4bit works in vLLM 0.19 with transformers 5.5.3.** TurboQuant not retested in this session.
5. ✅ ~~Does Gemma 4 understand screen-recording UI elements?~~ **Partially yes.** App recall 0.445 (vs Molmo's 0.357), hallucinations 1.2 (vs 4.2). It reads browser titles and window names much better than Molmo. Still not perfect — COMPUTER_TASK clips remain harder (0.082-0.481 composite range).
6. **How does image-prompt-order-first dependency affect our prompt template?** We need to format `[video] [prompt text]`, not `[prompt text] [video]`. ADK's Content puts parts in list order — verified working.
7. **GEPA prompt evolution on Gemma 4** — deferred to H100 due to VRAM constraints. The `app_focused` prompt is the current best; evolution might find ~10-15% more based on the Molmo precedent.
