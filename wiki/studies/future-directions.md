---
title: "Future Directions — Paths Beyond the Current Ceiling"
type: study
tags: [deliverable, futures, fine-tuning, encoder-swap, qwen2.5-vl, qlora, smol2operator, wishlist]
created: 2026-04-13
updated: 2026-04-13
status: planning
---

# Future Directions — Paths Beyond the Current Ceiling

The current open-source ceiling for computer-use video understanding is **0.431 composite** (olmOCR + Gemma 4 hybrid pipeline). This page documents 6 paths to push past it, ranked by feasibility.

> **Context**: The binding constraint is vision encoder resolution. No amount of prompting, model scaling, or pipeline engineering fixes what the encoder can't see. Every option below either uses a higher-resolution encoder, teaches the existing encoder to see better, or asks someone else to build one.

---

## Option 1: Qwen2.5-VL-7B in video mode

**Effort**: Days. **Status**: Blocked on 4090 (19K token overflow), ready for H200.

The closest thing to a free upgrade. Qwen2.5-VL has the same 1288px OCR engine as olmOCR AND supports native video. If it works, it collapses the two-model hybrid pipeline into a single model.

- **What to do**: Serve at `max_model_len=32768` on H200. Run on 5 fresh clips + 20-task manifest. Score with `programmatic_scorer.py`.
- **Success threshold**: composite > 0.431 (beats the hybrid pipeline)
- **Risk**: Qwen2.5-VL on keyframes (tested locally) showed 0.578 app recall but 21 hallucinations/clip — great OCR, bad temporal understanding from frames alone. Video mode may fix the temporal issue. Or it may not.
- **Runbook**: [12 (workstream 0)](../runbooks/12-h100-pass3-evolution.md), [13 (serving commands)](../runbooks/13-h200-platform-setup.md)

---

## Option 2: QLoRA fine-tune on psai data

**Effort**: 1-2 weeks. **Status**: Not started. Recipe fully researched.

Fine-tune Qwen2.5-VL-7B on the psai dataset's 3,167 labeled screen recordings with ground-truth event logs. Teaches the model what UI elements look like and how to describe computer-use actions.

### Recommended recipe

| Parameter | Value | Notes |
|---|---|---|
| **Base model** | Qwen2.5-VL-7B-Instruct | Best ecosystem, native video, proven recipes |
| **Framework** | HF TRL + PEFT or [2U1/Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune) | Both battle-tested on Qwen VL |
| **Method** | QLoRA (NF4 4-bit base, LoRA adapters) | ~38 GB VRAM on H100 |
| **LoRA rank** | 16 (start), 64 (if complex) | alpha = 2× rank |
| **Target modules** | `all-linear` | Covers attention + MLP + vision projection |
| **Learning rate** | 2e-4 (LM), 2e-5 (vision) | 10× smaller for vision — critical for stability |
| **Batch size** | 4, grad_accum 8 (effective 32) | |
| **Epochs** | 1-3 | 1 epoch often sufficient for large datasets |
| **Video input** | Native — `{"type": "video", "path": "..."}` | Qwen2.5-VL extracts frames automatically, no manual keyframe decomposition |
| **Hardware** | 1× H100 80 GB | ~38 GB VRAM measured. Fits easily. |
| **Estimated cost** | ~$50-100 pod time | 4-8 hours training |

### Training data format

```json
[
  {
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "video", "path": "/data/psai/cm99f660w_chunk00.mp4"},
          {"type": "text", "text": "Describe what the user does in this screen recording."}
        ]
      },
      {
        "role": "assistant",
        "content": [
          {"type": "text", "text": "1. User opens Chrome and navigates to apple.com..."}
        ]
      }
    ]
  }
]
```

The assistant response (training target) would be synthesized from the psai event logs — convert the ground-truth clicks/keystrokes/scrolls into natural-language step-by-step descriptions.

### Critical caveats

- **Do NOT combine QLoRA (4-bit) with vision tower training.** If unfreezing the vision tower, switch to 16-bit LoRA. QLoRA + vision training produces unstable gradients.
- **Freeze vision tower initially.** Only unfreeze if LM-only results are unsatisfactory. LM-only QLoRA teaches the model to interpret visual features better; it can't make the encoder see higher resolution.
- **Gemma 4 QLoRA is risky right now.** Model is 1 week old, Unsloth just added support, no community adapters exist. MoE variants (26B A4B) are explicitly NOT recommended for QLoRA (MoE routing + 4-bit quantization interact poorly). Use Qwen2.5-VL instead.
- **Molmo 2 is NOT in Unsloth's supported list.** Fall back to HF transformers + peft directly. Slower, more VRAM.

### What it fixes vs doesn't fix

- **Fixes**: LM interpretation of visual features, output format quality, hallucination patterns, task-specific vocabulary
- **Does NOT fix**: Encoder resolution (384px SigLIP 2 stays 384px, 1288px Qwen2.5-VL stays 1288px). Most valuable for Qwen2.5-VL (adequate encoder) and least valuable for Molmo 2 (weak encoder).

### Reference implementations

- [HF Cookbook: Fine-tuning Qwen2-VL-7B with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl) — ChartQA task, complete notebook
- [2U1/Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune) — SFT/DPO/GRPO, video support added Nov 2025
- [TheDenk/Qwen2.5-VL-3B-TrackAnyObject-LoRa-v1](https://huggingface.co/TheDenk/Qwen2.5-VL-3B-TrackAnyObject-LoRa-v1) — video object tracking LoRA, good reference for video-oriented config (r=64, 30 epochs, 16 frames max)

---

## Option 3: `/v1/files` endpoint for better video handling

**Effort**: Bug fix (hours on H200 with CUDA toolkit). **Status**: Upload works, video processing has dtype bug.

Alberto's vLLM PR ([#39003](https://github.com/vllm-project/vllm/pull/39003)) adds server-side file upload. When working, vLLM controls video decoding — more resolution budget goes to actual visual detail instead of base64 transport bloat.

- **What to do**: Rebuild the `feat/files-on-latest-main` branch on H200 (has CUDA toolkit). The branch is rebased onto upstream/main which includes the dtype fix (#38922).
- **What it fixes**: Eliminates base64 token inflation (19K → model-native token count). Cleaner API for production. Enables higher effective resolution per frame at the same context length.
- **Risk**: Low — upload mechanism confirmed working, just needs the dtype fix compiled.
- **Details**: [vLLM /v1/files entity](../entities/vllm-files-endpoint.md)

---

## Option 4: Swap the vision encoder

**Effort**: 1-2 months. **Status**: Concept only. Recipe fully researched.

Take Gemma 4's language model (strong reasoning, low hallucination, 3.82/5 in apples-to-apples) and replace its 550M encoder with Qwen2.5-VL's encoder (1288px, proven at 95.7% DocVQA). Retrain only the connector MLP (~50M params) that bridges the encoder to the LM.

### Recommended recipe (LLaVA-1.5 standard)

**Stage 1 — Connector-only (feature alignment)**:
- Freeze both Qwen2.5-VL encoder (dim=1280 output) and Gemma 4 LM
- Train a new 2-layer MLP: 1280 → Gemma 4 hidden_size (5376 for 31B, or 2560 for E4B) with GELU/SwiGLU activation
- Data: 558K LLaVA-style image-caption pairs (CC3M filtered subset — standard, freely available)
- Config: LR 1e-3, batch 256, 1 epoch
- Time: ~5-10 hours on 8×H100, ~1-2 days on 1×H100
- Cost: ~$25-50 on cloud A100s/H100s

**Stage 2 — Instruction tuning**:
- Unfreeze Gemma 4 LM (or use LoRA), keep encoder frozen, continue training connector
- Data: 665K LLaVA instruction-following data
- This teaches the model to follow multimodal instructions using the new encoder's features

**Optional Stage 1.5**: If weak, unfreeze encoder at very low LR (5e-6) to adapt to Gemma 4's representation space.

### Tooling

- **[xtuner](https://github.com/InternLM/xtuner)**: InternLM's framework with explicit support for encoder swap experiments. Has `LLaVA-Proxy` recipe for plugging arbitrary encoders into arbitrary LMs.
- **[LLaVA-OneVision-1.5](https://github.com/LLaVA-VL/LLaVA-NeXT)**: The reference implementation for multi-stage VLM training.
- **Data**: LLaVA-558K (Stage 1) and LLaVA-665K (Stage 2) are standard, well-documented datasets.

### Risk factors

- **Gemma 4's bidirectional vision attention** in the LLM may be co-trained with specific encoder output patterns. A foreign encoder's features may not work as well — empirical testing needed.
- **Variable token budget mismatch**: Qwen2.5-VL produces variable tokens via its spatial merger (256-1280 range); Gemma 4's native system expects 70-1120. Similar ranges, but the LM-side positional encoding (Gemma 4's p-RoPE) needs to be compatible with Qwen2.5-VL's 2D-RoPE.
- **31B dense requires multi-GPU** even for projector-only training (~62 GB weights in BF16). The 26B MoE is not recommended for this (MoE routing adds complexity to connector training).

### Prior art

| Project | Approach | Data | Time |
|---|---|---|---|
| LLaVA-1.5 (2023) | CLIP → Vicuna via 2-layer MLP | 558K + 665K | ~20h on 8×A100 |
| InternVL (2024) | InternViT → LLaMA via QLLaMA connector | 12M | Days on cluster |
| Molmo 2 (2025) | SigLIP 2 → Qwen3 via connector MLP | Proprietary | Not disclosed |
| Cambrian-1 (2024) | Multiple encoders → LLaMA via spatial vision aggregator | 7M | ~30h on 32×A100 |

Connector-only training (Stage 1) is well-established and cheap. The total cost of Stage 1 + 2 is ~$100-300 on cloud GPUs. The unknown is empirical quality — you won't know if Gemma 4's attention patterns accept Qwen2.5-VL's features until you try.

---

## Option 5: Ask Google for Gemma 4 improvements

**Effort**: Free (if you have access). **Status**: Wishlist documented.

The [Gemma 4 feature wishlist](../entities/gemma-4-wishlist.md) has 7 items. The two highest-impact:

1. **Higher-resolution encoder option** (768px or 1024px native) — one training run from Google
2. **UI/screenshot data in the training mix** — they have it from Chrome/Android telemetry

Combined, these would close most of the gap to Gemini 2.5 Pro on computer-use. One Google training run = months of external work.

- **What it fixes**: The encoder constraint at the source.
- **Risk**: Depends entirely on Google's roadmap and whether they see computer-use as a priority for open models.

---

## Option 6: Purpose-build a screen-description model

**Effort**: 3-6 months. **Status**: Concept only. Recipe researched via Smol2Operator.

No published open-source model is specifically trained for **computer-use video description** (as opposed to GUI agent action). The closest:
- UI-TARS: agent (acts on screens), fails at description (0.000 composite in our test)
- olmOCR: OCR (reads text), no action understanding
- Molmo 2: general VLM with video, no UI training data

### The Smol2Operator blueprint (adapted for description)

[Smol2Operator](https://huggingface.co/blog/smol2operator) (HuggingFace, fully open, Apache 2.0) shows how to add GUI grounding to any VLM in two SFT phases. Their recipe on SmolVLM2-2.2B reached 61% ScreenSpot-V2 for agent tasks. We adapt it for description tasks.

**Phase 1 — Spatial perception ("what's on screen")**:
- Train: given a screenshot, describe all visible UI elements (app names, text, buttons, layout)
- Data: [aguvis-stage-1](https://huggingface.co/datasets/smolagents/aguvis-stage-1) (459K examples) for the grounding part. PLUS psai keyframes with OCR text as synthetic labels (our olmOCR outputs provide this for free).
- Config: Full fine-tune or LoRA on Qwen2.5-VL-7B. TRL SFTTrainer, BF16, cosine LR. ~6h on 8×H100.

**Phase 2 — Temporal reasoning ("what changed, what was the sequence")**:
- Train: given a video clip, describe the action sequence step-by-step
- Data: psai 3,167 videos with event logs converted to natural-language descriptions. Augmented with Screen2Words, GUI-World training splits, or synthetically generated descriptions via Claude/GPT-4o.
- Config: Continue SFT from Phase 1 checkpoint. Video input (Qwen2.5-VL handles natively). ~12h on 8×H100.
- Note: [aguvis-stage-2](https://huggingface.co/datasets/smolagents/aguvis-stage-2) (784K examples, 458 GB) was designed for agent action but could be adapted — change action labels to description labels.

**What changes from Smol2Operator's agent recipe:**
- **Remove the action space entirely.** No click coordinates, no type commands. Replace with description vocabulary.
- **Replace ScreenSpot-V2 eval** with our `programmatic_scorer.py` (composite, app_recall, hallucination count).
- **Base model**: Qwen2.5-VL-7B instead of SmolVLM2-2.2B (much stronger encoder, 7× more params).
- **Two-phase stays the same**: perception first, then reasoning. Loss masking on non-assistant tokens. BF16, cosine LR.

### What you'd produce

The first open model specifically trained for computer-use video description. Not an agent (doesn't act), not just OCR (understands actions), not just a VLM (trained on UI data).

- **Base model**: Qwen2.5-VL-7B (1288px encoder, native video, Apache 2.0)
- **Training data**: psai 3,167 videos + event logs + Phase 1 grounding data + synthetic descriptions
- **Estimated compute**: ~$500-1000 of H100 time (18h of 8×H100, or proportionally on fewer GPUs)
- **Expected composite**: 0.65-0.75 (projected, based on the encoder quality + UI-specific training)

### Risk

Training data curation is the hardest part — converting 3,167 event logs into high-quality step-by-step descriptions requires either (a) a strong LLM to synthesize them (Claude, GPT-4o — cost for 3K videos ~$50-100) or (b) manual annotation (expensive). The model training itself is straightforward (Smol2Operator proved the recipe works). It's engineering + data work, not research.

### Resources

| Resource | Link |
|---|---|
| Smol2Operator blog | [huggingface.co/blog/smol2operator](https://huggingface.co/blog/smol2operator) |
| Training code | [github.com/huggingface/smol2operator](https://github.com/huggingface/smol2operator) |
| Phase 1 data | [smolagents/aguvis-stage-1](https://huggingface.co/datasets/smolagents/aguvis-stage-1) (459K) |
| Phase 2 data | [smolagents/aguvis-stage-2](https://huggingface.co/datasets/smolagents/aguvis-stage-2) (784K, 458 GB) |
| GUI-Actor data | [cckevinn/GUI-Actor-Data](https://huggingface.co/datasets/cckevinn/GUI-Actor-Data) |
| psai dataset | [anaisleila/computer-use-data-psai](https://huggingface.co/datasets/anaisleila/computer-use-data-psai) (3,167 videos) |

---

## Summary

| Option | Effort | Compute Cost | Expected composite | Fixes encoder? | Status |
|---|---|---:|---:|---|---|
| 1. Qwen2.5-VL video mode | Days | $0 (inference only) | ~0.45-0.55 | Yes (1288px) | Ready for H200 |
| 2. QLoRA fine-tune | 1-2 weeks | ~$50-100 (H100 pod) | ~0.40-0.50 | No (LM only) | Recipe fully researched |
| 3. `/v1/files` endpoint | Hours (bug fix) | $0 | ~0.45 (indirect) | Indirect | Bug identified, rebased |
| 4. Encoder swap | 1-2 months | ~$100-300 (Stage 1+2) | ~0.55-0.65 | Yes | Recipe fully researched |
| 5. Ask Google | Free | $0 | ~0.60+ | Yes | Wishlist documented |
| 6. Purpose-build model | 3-6 months | ~$500-1000 (2-phase SFT) | ~0.65-0.75 | Yes + training | Recipe researched via Smol2Operator |

**The practical path**: 1 → 2 → 3 → (decide whether 4-6 are worth the investment based on results from 1-3).

**Total cost to exhaust options 1-3**: ~$50-100 and 2 weeks. These are the "try before you invest" options. Options 4-6 are the "build a product" options, with increasing investment and increasing ceiling.
