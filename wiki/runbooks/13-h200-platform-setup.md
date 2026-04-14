---
title: "Runbook 13 — H200 Platform Setup for VLM Computer-Use"
type: runbook
tags: [runbook, h200, vllm, platform, setup, qwen2.5-vl, gemma-4, molmo2, olmocr]
created: 2026-04-13
updated: 2026-04-13
hardware: "H200 141GB HBM3e"
audience: "Platform / infrastructure team"
---

# Runbook 13 — H200 Platform Setup for VLM Computer-Use

Per-model vLLM serving commands for H200 (141 GB HBM3e). These are the models validated in the [ceiling study](../studies/vlm-computer-use-capability-ceiling.md) with measured quality scores and known gotchas.

> **2026-04-13 update**: Molmo 2-4B 20-task baseline established at **0.303 composite**. MARINE prompt-grounding tested and failed. DeepEval CI pipeline working (`deepeval test run scripts/test_computer_use.py`). UI-TARS failed (agent model, not description model). **Qwen2.5-VL-7B in video mode is the #1 experiment** — couldn't test on 4090 due to 19K token overflow at 24 GB.

## Quick reference

| Model | VRAM | Best Use | Composite Score | Gotchas |
|---|---:|---|---:|---|
| **Qwen2.5-VL-7B** | ~20 GB | **Single-model video+OCR** (untested on video locally — needs H200) | TBD (projected ~0.5+) | Video needs `max_model_len>=32768` |
| **Gemma 4-26B MoE AWQ** | ~22 GB | Best tested VLM for actions | 0.379 | Needs transformers >= 5.5 in container |
| **olmOCR FP8** | ~15 GB | OCR pipeline step (text reading) | 0.689 app recall | Images only, not a VLM |
| **Molmo 2-8B** | ~20 GB | Best action recall (if filtered) | 0.341 | Rejects system messages, `freq_penalty` crashes |
| **Molmo 2-4B** | ~16 GB | Lighter alternative | 0.341 | Same gotchas as 8B |

## Model serving commands

### 1. Qwen2.5-VL-7B — THE EXPERIMENT TO RUN FIRST

The most promising single-model replacement for the hybrid pipeline. Couldn't test video mode on 4090 (19K video tokens overflow 24 GB). On H200 it's trivial.

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.30 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --trust-remote-code \
  --enforce-eager \
  --port 8100
```

**VRAM**: ~20 GB model + ~10 GB KV at 32K = ~30 GB. Uses 21% of H200's 141 GB.

**Why this matters**: Qwen2.5-VL is olmOCR's base model (95.7% DocVQA OCR) AND supports native video. If it scores > 0.431 on our psai clips in video mode, it **replaces the entire hybrid pipeline** (olmOCR + Gemma 4) with one model.

### 2. Gemma 4-26B MoE AWQ-4bit

Currently the best VLM for actions in our tests (0.379 composite, 1.2 hallucinations/clip).

```bash
# REQUIRES custom container with transformers >= 5.5
# Build: podman build -t vllm-gemma4 - <<< 'FROM vllm/vllm-openai:latest\nRUN pip install --upgrade transformers'

# Then serve:
vllm serve cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit \
  --dtype auto \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.20 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --trust-remote-code \
  --enforce-eager \
  --port 8100
```

**VRAM**: ~22 GB at 4096 context. ~28 GB at 8192.

**Gotcha**: Standard `vllm/vllm-openai:latest` does NOT recognize `gemma4` model type. You MUST upgrade transformers inside the container.

**Optimal config**: temperature=0.7, `app_focused` prompt (386 chars).

### 3. Gemma 4-26B MoE BF16 (full precision)

On H200 you can skip AWQ quantization and run full BF16.

```bash
# Same custom container requirement
vllm serve google/gemma-4-26B-A4B-it \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.50 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --trust-remote-code \
  --enforce-eager \
  --port 8100
```

**VRAM**: ~50 GB BF16 + KV. Fits easily on H200.

### 4. olmOCR FP8 (OCR pipeline step)

For the hybrid pipeline (olmOCR text + VLM actions).

```bash
vllm serve allenai/olmOCR-2-7B-1025-FP8 \
  --dtype auto \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.15 \
  --limit-mm-per-prompt '{"image": 1}' \
  --trust-remote-code \
  --port 8200
```

**VRAM**: ~15 GB. Can coexist with any VLM on H200.

**Note**: Images only. For the hybrid pipeline, extract keyframes first, OCR them, then switch to the VLM for video.

### 5. Molmo 2-8B

Best action recall (0.433) but high hallucination (4.6/clip).

```bash
vllm serve allenai/Molmo2-8B \
  --dtype auto \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.20 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --trust-remote-code \
  --enforce-eager \
  --port 8100
```

**VRAM**: ~20 GB.

**Gotchas**:
- Rejects `role="system"` messages (400 error). Use the `MolmoFriendlyLiteLlm` shim from `scripts/adk_molmo_compat.py` or avoid system messages.
- `frequency_penalty > 0` crashes vLLM (CUDA assertion error). Use prompt-side repetition limits instead.
- Optimal config: temperature=0.0, `app_focused` prompt.

## Coexistence on H200

141 GB lets you run multiple models simultaneously:

```
Qwen2.5-VL-7B at 32K context:  ~30 GB
olmOCR FP8 on port 8200:       ~15 GB
Ollama gemma3:27b (judge/eval): ~18 GB
                                -------
Total:                          ~63 GB  (45% of H200)
```

Or for the full eval pipeline:
```
Gemma 4-26B BF16 at 8K context: ~55 GB
Ollama Qwen3-30B-A3B (judge):   ~14 GB
Ollama gemma3:27b-ctx16k (GEPA): ~18 GB
                                  -------
Total:                           ~87 GB  (62% of H200)
```

## Best prompt (validated across Molmo 2 and Gemma 4)

```
You are watching a screen recording of a computer task. Your job is to identify:
1. What application or website is being used (name it exactly)
2. What the user is trying to accomplish
3. The specific sequence of clicks, typing, and scrolling actions

Only report what you can clearly see. If you cannot read text on screen,
say so. Do not invent or guess any details. Maximum 12 steps.
```

386 chars. Outperformed the 961-char forensic_v3 evolved prompt on both model families.

## Connections

- [Capability-ceiling study](../studies/vlm-computer-use-capability-ceiling.md) — source of all quality scores
- [Gemma 4 entity](../entities/gemma-4.md) — model details + 4090 sweep results
- [Molmo 2 entity](../entities/molmo-2.md) — ceiling characterization
- [olmOCR entity](../entities/olmocr.md) — hybrid pipeline details
- [vLLM /v1/files PR](../entities/vllm-files-endpoint.md) — file upload for video (not yet in upstream)
- [Eval frameworks](../concepts/eval-frameworks.md) — DeepEval + local judge setup
