---
title: "Unsloth"
type: entity
tags: [unsloth, finetuning, lora, qlora, triton, peft, vlm-finetune, apache-2]
created: 2026-04-10
updated: 2026-04-10
sources: [unsloth-research]
---

# Unsloth

**A Triton-kernel-fused wrapper around HuggingFace `transformers` + `peft` for dramatically faster LoRA / QLoRA finetuning.** The leading choice for LoRA finetuning when the target model is in their supported list. Notable for this kt's planned finetune follow-up study, with one significant gap for our specific use case: **no native video input**.

**License**: Apache 2.0
**Package**: `pip install unsloth`
**Home**: [unsloth.ai](https://unsloth.ai/docs)
**Source**: [github.com/unslothai/unsloth](https://github.com/unslothai/unsloth)

## Headline claims

From their docs + README (unverified by us as of 2026-04-10):

- **2× faster** training vs stock HuggingFace transformers
- **70% less VRAM** during training vs stock
- **No accuracy loss** in their benchmarks
- **12× faster MoE training** with 35% less VRAM (recent optimization — relevant to Gemma 4-26B A4B MoE)
- **80% less VRAM for GRPO / FP8 RL** (their "most efficient RL library" claim)
- **7× longer context RL** vs other setups
- **500K context** for 20B models on 80GB GPUs
- **500+ models** supported across text, vision, audio, embedding

## What Unsloth supports for VLM finetuning

Confirmed from their vision finetuning docs page ([source](https://unsloth.ai/docs/basics/vision-fine-tuning)), 2026-04-10:

| Model | Unsloth notebook | Our interest |
|---|---|---|
| Gemma 3 (4B) Vision | `Gemma3_(4B)-Vision.ipynb` | **HIGH** — closest working reference for Gemma 4 Vision support |
| Qwen 3 VL (8B) | `Qwen3_VL_(8B)-Vision.ipynb` | Medium — Qwen backbone is inside Molmo 2 |
| Qwen 2.5 VL (7B) | `Qwen2.5_VL_(7B)-Vision.ipynb` | Medium — video-mature Qwen family |
| Llama 3.2 Vision (11B) | `Llama3.2_(11B)-Vision.ipynb` | Low — different family |
| Pixtral / Ministral 3 (12B) | `Pixtral_(12B)-Vision.ipynb` | Low — different family |

**Gemma 4 status**: listed as a featured model on the main docs (*"Run and train Google's new models directly in Unsloth Studio!"*) but the vision finetuning page specifically lists Gemma **3** 4B Vision, not Gemma 4. Gemma 4 text finetuning is confirmed; Gemma 4 Vision finetuning status is ambiguous and needs a direct test before committing to this path. The Gemma 3 Vision notebook is the closest known-working reference.

**Molmo 2 status**: NOT in the supported model list. Molmo 2 uses a custom architecture (`Molmo2ForConditionalGeneration`) that would need Unsloth-side patches. For a Molmo 2 finetune, **fall back to HF transformers + peft directly**, accept the loss of Unsloth's speed/VRAM optimizations.

**Methods supported**: LoRA, Rank-stabilized LoRA (RSLoRA), LoftQ (quantized initialization), GRPO for RL. Standard `SFTTrainer` interface from `trl`. Compatible with `peft` configuration patterns.

## ⚠️ Critical gap for our use case: no native video input

**Unsloth's vision finetuning path is single-image or multi-image only.** Video input is not a first-class modality. Confirmed against their 2026-04-10 docs and model notebooks — all VLM notebooks use image datasets.

**This is a Unsloth design choice**, not a general VLM-training limitation. Video VLM finetuning absolutely exists via other frameworks:

| Framework | Video VLM training | Speed vs Unsloth |
|---|---|---|
| **Unsloth** | ❌ image-only | Fastest (2× / -70% VRAM) |
| **HF transformers + peft** (direct) | ✅ any VLM whose processor handles video | Baseline (no fusions) |
| **ms-swift (ModelScope)** | ✅ claimed "mixed modality with video" | ~HF direct |
| **LLaVA-NeXT-Video repo** | ✅ native video training loop | Research-grade |
| **Axolotl** | Partial, evolving | ~HF direct |

So the real tradeoff for our study is: **speed (via Unsloth, requires image decomposition) vs video-native training (via HF direct or ms-swift, slower)**.

## Workaround paths to use Unsloth with video data

If the study target is a Unsloth-supported model (Gemma 3/4 Vision, Qwen VL), these are the options:

1. **Keyframe decomposition**: extract N representative frames per video (uniformly sampled or PySceneDetect-based), train on `(frame_list, description)` tuples via Unsloth's multi-image dataset API. Closest to video training without needing video support. Recommended starting point.
2. **Single-frame training**: pick 1-3 frames per video. Simplest, fastest, loses all temporal info.
3. **Pre-encoded frames**: decode all videos to fixed-N-frame numpy arrays upstream, save once, train on that.
4. **Fall back to HF PEFT directly** for video-native training on Unsloth's supported models. Loses the speedup but keeps temporal signal.

For Gemma 4 on computer-use video specifically: **option 1 (keyframe decomposition)** is the pragmatic starting point. It's the cleanest fit for Unsloth's existing Gemma 3 Vision notebook pattern, and the text reading / action accuracy failure modes the first pass identified should still be learnable from keyframe sequences.

## Hardware

- **NVIDIA**: primary target, H100 / A100 / 4090 / 3090 tested
- **Intel GPUs**: supported
- **CPU-only**: supported for smaller models
- **OS**: Linux, macOS, Windows (via WSL2 or Docker)
- **Docker**: official image; works in WSL2 and standard Docker
- **Multi-GPU**: supported (specifics in their multi-GPU docs)

## Relevance to the kt

Unsloth is the **first tool we'd reach for** when:

1. The finetune target is Gemma 4 or Gemma 3 Vision (supported models, big speed gain)
2. The training data can be decomposed to images or is already in image form (e.g. AgentNet / OpenCUA, which is MIT-licensed and ships PNG sequences + pyautogui ground truth — actually easier for Unsloth than our MP4 psai data)
3. VRAM pressure matters (training on the laptop 4090 vs needing H100)
4. Fast iteration cycles matter more than modeling fidelity

Unsloth is the **wrong tool** when:

1. Training on native video with temporal loss signals
2. Target model is Molmo 2 (unsupported, custom architecture)
3. Need full-model finetune (Unsloth is LoRA/QLoRA-first, full SFT is supported but not their sweet spot)

## Planned use in the kt's finetune follow-up study

Sketch committed in `raw/unsloth-research.md`. Summary:

- **Base model**: `google/gemma-4-E4B-it` (pilot, fits laptop) → `google/gemma-4-26B-A4B-it` (final, needs H100)
- **Training data**: AgentNet / OpenCUA PNG sequences (no video decode needed — Unsloth-friendly out of the box)
- **Method**: LoRA via `FastVisionModel.from_pretrained` + `SFTTrainer` (wrapped by Unsloth)
- **Eval**: run the finetuned checkpoint through `scripts/run_harness.py` → `scripts/run_judge.py` on the same first-pass 20-task test sample
- **Pre-registered success threshold**: baseline Gemma 4-26B A4B scored 3.671 on the first-pass rubric. **Target: +0.3 points → 3.971+** as the minimum bar for "the finetune demonstrably adapted to the domain".
- **Cost estimate**: H100 at $3/hr × 8-16 hr LoRA training + ~$5 eval = **~$30-55 per training attempt**.

**Open questions** flagged in the research notes:
1. Is Gemma 4 Vision finetuning actually live in Unsloth as of 2026-04-10? (Gemma 3 Vision is confirmed; Gemma 4 Vision status is ambiguous.)
2. Does LoRA on the decoder alone help the vision-tower failure modes from the first pass (text reading 1.87 / 5)? Unlikely — need to target vision tower projections.
3. Is Unsloth's single-image path sufficient for computer-use domain adaptation?
4. Right holdout split between AgentNet (training) and our first-pass psai 20-task sample (eval)?

## Connections

- [Unsloth research notes (raw)](../../raw/unsloth-research.md) — full extraction with docs / GitHub citations and all the alternate framework analysis
- [Gemma 4 entity](gemma-4.md) — the likely target base model for the finetune study
- [Molmo 2 entity](molmo-2.md) — not a Unsloth target (unsupported), would need HF PEFT direct
- [VLM computer-use comparison (first pass)](../studies/vlm-computer-use-comparison.md) — the baseline a finetune study would be measured against
- [VLM computer-use capability ceiling (pass 2)](../studies/vlm-computer-use-capability-ceiling.md) — the pre-finetune per-model-tuning study that's currently the next planned run
- [molmo-video-analyzer project](molmo-video-analyzer-project.md) — sibling project; its Exp 032 attempted a TurboQuant + Gemma 4 integration that failed on transformers 5.x API changes. Any Unsloth + Gemma 4 work here should coordinate with that effort
- [AgentNet / OpenCUA](../concepts/computer-use-datasets-landscape.md) — the dataset that Unsloth's single-image requirement makes *easier* to use than psai (PNG-native)

## Open questions

1. **Exact VRAM requirements per Gemma 4 variant** — Unsloth's "70% less" claim has no base number published. Need to benchmark on the 4090 before committing H100 time.
2. **Does Unsloth preserve Gemma 4's built-in `<|channel>thought<channel|>` reasoning channel** under LoRA? The chat template is what triggers thinking; LoRA typically doesn't touch the tokenizer or chat template, so it should be fine, but worth testing.
3. **Gemma 4 Vision status**: direct test by cloning the Gemma 3 Vision notebook and swapping the model name. ~30 minutes, no pod needed.
4. **ms-swift video support**: if Unsloth can't do Gemma 4 Vision, is ms-swift a better fit than raw HF transformers? Worth a focused research pass.
5. **Cross-framework comparison study**: if we run the same LoRA finetune via Unsloth (image) vs HF direct (video) on the same training data, how much does native video training actually matter? This is a publishable result on its own.
