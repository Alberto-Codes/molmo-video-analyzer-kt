# Unsloth — research notes for the finetune branch

**Research date**: 2026-04-10
**Sources**: `https://unsloth.ai/docs` (main), `https://unsloth.ai/docs/models/gemma-4`, `https://unsloth.ai/docs/basics/vision-fine-tuning`, `https://github.com/unslothai/unsloth` README

Fetched for the purpose of scoping a Molmo 2 / Gemma 4 finetune follow-up study. Covers what Unsloth currently supports, what's missing for our use case, and the concrete pivot options.

## What Unsloth is

A Python library that wraps HuggingFace `transformers` + `peft` with fused Triton kernels to accelerate LoRA / QLoRA finetuning. Same model checkpoints, same `TrainingArguments`, but dramatically less memory and faster training on supported architectures.

Self-description (from main docs): *"Unsloth is a platform that enables users to run and train AI models on your own local hardware. It streamlines local training, inference, data handling, and deployment across numerous models."*

**Headline claims** (from README + docs, unverified by us):

- **2× faster** training vs stock HuggingFace
- **70% less VRAM** vs stock HuggingFace
- **No accuracy loss** (their phrasing)
- **12× faster MoE training with 35% less VRAM** (recent optimization)
- **80% less VRAM for GRPO / FP8 RL** (most efficient RL library, their phrasing)
- **7× longer context RL** vs other setups
- **500K context for 20B models on 80GB GPUs**
- **1.8-3.3× faster embedding finetuning**
- **500+ models supported** across text / vision / audio / embedding

**License**: Apache 2.0 (open source)
**Hardware**: NVIDIA, Intel, CPU; Linux / macOS / Windows; Docker on WSL2 / Linux
**Package**: `pip install unsloth`

## What Unsloth supports for vision-language finetuning

From `unsloth.ai/docs/basics/vision-fine-tuning`, as of 2026-04-10:

| Model | Unsloth notebook | Our interest |
|---|---|---|
| Qwen 3 VL (8B) | `Qwen3_VL_(8B)-Vision.ipynb` | Medium — Qwen backbone similar to Molmo 2 |
| Qwen 2.5 VL (7B) | `Qwen2.5_VL_(7B)-Vision.ipynb` | Medium — same |
| Gemma 3 (4B) Vision | `Gemma3_(4B)-Vision.ipynb` | **HIGH** — architecture closest to Gemma 4, immediately relevant baseline |
| Llama 3.2 Vision (11B) | `Llama3.2_(11B)-Vision.ipynb` | Low — different family |
| Pixtral / Ministral 3 (12B) | `Pixtral_(12B)-Vision.ipynb` | Low — different family |

**Methods supported**: LoRA, Rank-stabilized LoRA (RSLoRA), LoftQ (quantized initialization). GRPO for RL. Standard `SFTTrainer` interface.

**Input modality**: **single-image or multi-image** (multi-image via dataset-level processing). **Video input is NOT supported as a first-class modality.**

## What's missing for our use case

### Critical gap: no video input in Unsloth (but video training exists elsewhere)

**The Unsloth-specific constraint**: as of 2026-04-10 docs, Unsloth's vision finetuning path handles single-image and multi-image datasets, not video. This is a Unsloth design choice (the Triton kernel fusions they specialize in are tuned for image inputs), not a fundamental VLM training limitation.

**Video VLM finetuning absolutely exists via other frameworks**:

| Framework | Video VLM training | Models supported | Speed vs Unsloth |
|---|---|---|---|
| **Unsloth** | ❌ single-image / multi-image only | Gemma 3/4, Qwen 2.5/3 VL, Llama 3.2 Vision, Pixtral | Fastest, 70% less VRAM |
| **HF transformers + peft (direct)** | ✅ works for any VLM whose processor handles video | **Any HF model** including Molmo 2 (`trust_remote_code=True`), Gemma 4 Vision, Qwen 2.5/3 VL | Baseline (no fusion) |
| **ms-swift (ModelScope)** | ✅ documented "mixed modality training with text, images, video and audio"; details thin, example scripts exist | 400+ multimodal models per README, likely Qwen-family best-supported | ~similar to HF direct per their claims |
| **LLaVA-NeXT-Video repo** | ✅ native video training loop | LLaVA-NeXT-Video family only | Research-grade, not production-optimized |
| **Axolotl** | Partial — multimodal support growing; video story evolving | Various | Similar to HF direct |

**So the real choice is a speed/modality tradeoff**:

- **Unsloth** = 2× faster, 70% less VRAM, but **can't see video** — you have to decompose to images
- **HF transformers + peft direct** = full video support, slower, more VRAM — runs fine on H100 but forget the laptop 4090 for anything over 8B
- **ms-swift** = middle ground, video support claimed, Qwen-family best tested
- **Academic video-native repos** = best for domain-specific architectures they target, worst for ad-hoc use

**Workaround paths if we stay on Unsloth** (and lose the video path):

1. **Keyframe decomposition** — extract N representative frames per video, train via Unsloth's multi-image dataset API. Closest to video training without needing video support. Unsloth handles the image part fast; you lose some temporal binding in the loss function but keep most of the signal.
2. **Single-frame training** — pick 1-3 frames per video (middle, high-motion, last). Simplest, fastest, loses temporal info entirely.
3. **Pre-encoded frames** — decode all videos to fixed-N-frame numpy arrays upstream, save as a dataset, train on that. Same as #1 but preprocessing done once.

**Recommendation**:

- **If the finetune target is Gemma 4** (the open-frontier winner from first pass): try Unsloth first with keyframe decomposition. It's the fastest iteration path and Gemma 4 is likely Unsloth-supported (confirmed for text, ambiguous for vision). Fall back to HF direct if Unsloth can't load Gemma 4's vision tower.
- **If the finetune target is Molmo 2**: **skip Unsloth entirely.** Molmo 2 isn't in their supported list, uses a custom architecture, and would need upstream patches Unsloth is unlikely to accept quickly. Go straight to HF transformers + peft on an H100, accept the slower training wall time, and train on real video via Molmo 2's native video processor. ~8-24 hours per run on H100, ~$25-75.
- **If the question is "which open VLM is easiest to domain-adapt for computer-use video"**: Qwen 2.5/3 VL via ms-swift is probably the lowest-friction path. Qwen VLs have mature video training pipelines, ms-swift targets that family specifically, and the Qwen backbone is already inside Molmo 2. This is the path a practitioner without prior architecture attachment would pick.

For our [capability ceiling follow-up](../wiki/studies/vlm-computer-use-capability-ceiling.md): start with Gemma 4 on Unsloth + keyframes (cheapest iteration), and reserve Molmo 2 video-native finetune as a separate experiment on HF direct if the Gemma 4 approach validates the methodology.

### Molmo 2 not listed

The Unsloth README and docs don't mention Molmo or Molmo 2 anywhere. Molmo 2 uses a custom architecture (`Molmo2ForConditionalGeneration`) that needs per-model patches for Unsloth's kernel fusion to work. Options:

1. **Hope it works via Unsloth's generic HF path**: Unsloth advertises 500+ models. For architectures Unsloth hasn't specifically optimized, it may still run via the default `FastLanguageModel.from_pretrained` path, just without the 2× speedup. Worth testing before writing it off.
2. **Upstream a Molmo 2 Unsloth PR**: would need custom Triton kernel work for Molmo 2's unique fusion points. Large effort, uncertain acceptance timeline.
3. **Use HF PEFT directly** for Molmo 2: works with any HF model via `trust_remote_code=True`. No Unsloth optimizations but guaranteed to work.
4. **Train Gemma 4 / Gemma 3 Vision instead**: if the study question is "can a domain-adapted open VLM beat Gemini 2.5 Pro on computer-use video?", and Unsloth supports Gemma directly, then **skip Molmo 2 for the finetune study** and focus on Gemma. Simpler path, clearer methodology. Molmo 2's first-pass failure (2.02 / 5) already tells us it's the wrong base for this task anyway.

**Recommendation**: start with **Gemma 4 (or Gemma 3 Vision as a known-working baseline)** via Unsloth, rather than Molmo 2. The first pass already established that Gemma 4 is the open-frontier tier and that Molmo 2 is out of domain. Fine-tuning should lean into the model family that's closest to working.

### Gemma 4 vision finetune status is ambiguous

- Unsloth's README and main docs list Gemma 4 as a featured model: *"Run and train Google's new models directly in Unsloth Studio!"*
- The Gemma 4 docs page (`unsloth.ai/docs/models/gemma-4`) mentions fine-tuning generically but doesn't confirm vision-specific support — the page I fetched was mostly about inference.
- The vision finetuning page specifically lists **Gemma 3 (4B) Vision**, not Gemma 4.

Interpretation: **Gemma 4 text finetuning is supported**, but **Gemma 4 vision finetuning** may or may not work out of the box. Unsloth's architecture-specific fusions are usually added per variant after the model ships — Gemma 4 was released April 2026 (very recent), so the vision fine path may still be in progress.

**How to verify**: the Gemma 3 (4B) Vision notebook is the closest working reference. Clone it, swap the `model_name` to `google/gemma-4-E4B-it` or `google/gemma-4-26B-A4B-it`, and see if `FastVisionModel.from_pretrained` accepts it. If yes → full path open. If it errors → either use the Gemma 3 Vision notebook as-is (known-working) or file a Unsloth issue requesting Gemma 4 VLM support.

## Finetune study sketch (revised with Unsloth constraints)

**Revised study question**: *"Can a LoRA finetune on computer-use video frames recover any of the 2.5-point rubric gap that the first pass revealed for open VLMs?"* Focus shifted from Molmo 2 (not Unsloth-supported) to **Gemma 4** (supported, already the open-frontier tier).

**Training data source** (in preference order):

1. **AgentNet / OpenCUA** — MIT-licensed, 22.6K trajectories, pyautogui ground truth per step. PNG sequences, not MP4 — actually **easier** for Unsloth because we don't need video support. Can train directly on the PNG frames with pyautogui actions as targets.
2. **psai holdout** — use the ~3100 psai tasks not in our first-pass 20-task test sample. Requires decomposing each MP4 to keyframes upstream. MIT-licensed.
3. **Synthetic**: run Gemini 2.5 Pro on every video in a training pool, use its output as supervision (distillation). Expensive and introduces a teacher-student quality ceiling.

**Recommendation**: **AgentNet first**. Already has per-step annotations, already in PNG (no video decode), and is the largest available high-quality corpus.

**Method**:

- Base model: `google/gemma-4-E4B-it` (smaller, fits 24 GB laptop; faster iteration) for pilot, then `google/gemma-4-26B-A4B-it` for final
- Method: LoRA via Unsloth `FastVisionModel`
- LoRA config: r=16, alpha=16, dropout=0, target_modules=q_proj,k_proj,v_proj,o_proj + maybe `gate_proj,up_proj,down_proj` depending on Unsloth's Gemma 4 Vision patch
- Batch size: 1 per device, gradient_accumulation_steps=4-8
- LR: 2e-4 (LoRA standard)
- Epochs: 1-2 initially
- Max seq length: 2048-4096 (video content is heavy)

**Eval**: run the finetuned model through our existing `scripts/run_harness.py` → `scripts/run_judge.py` pipeline on the same 20 first-pass tasks. **Compare to baseline Gemma 4-26B A4B's first-pass score of 3.671.** Pre-registered success threshold: **+0.3 points overall** (i.e. 3.971+) = the finetune demonstrably adapted to the domain. Anything less is inconclusive, anything more is publishable.

**Cost**: H100 at $3/hr × ~8-16 hours for LoRA training = **$24-48 per run**. Plus ~$5 for eval. **~$30-55 per training attempt.**

**Risks**:

1. **Gemma 4 VLM Unsloth support may not be ready** — fall back to Gemma 3 4B Vision as a known-working baseline, which also gives us a vision-encoder comparison point
2. **AgentNet may need re-encoding to match Gemma 4's expected frame format** — investigate before committing compute
3. **LoRA may not be expressive enough** for domain adaptation to a new distribution — the "vision-encoder + text-decoder" split means LoRA on the text side might not touch the visual failure modes the first pass identified (text reading, UI element recognition). QLoRA with `target_modules` also covering the vision tower is a stronger bet but eats more VRAM

## Open questions for the finetune study

1. **Is Gemma 4 Vision finetuning live in Unsloth, or only Gemma 4 text?** Verify via Gemma 3 Vision notebook swap test (~30 min on laptop, no pod).
2. **Does LoRA on the text-decoder alone help the text_reading failure mode?** Unlikely — text reading is a vision-tower limitation. LoRA needs to touch vision or this is pointless.
3. **Is Unsloth's single-image training path sufficient** for domain adaptation, or do we need multi-image to capture temporal context? Single-image is faster to iterate; multi-image is closer to the inference distribution.
4. **What's the right holdout split** between AgentNet training data and the first-pass 20-task test sample to avoid contamination?
5. **Does Unsloth+Gemma 4 run on a 24 GB 4090** for pilot iteration, or do we need H100 from day 1? Based on Unsloth's claim of 70% less VRAM, Gemma 4-E4B (8B) should fit comfortably. Gemma 4-26B A4B MoE may need H100.

## What this research did NOT answer

- **Exact VRAM requirements per Gemma 4 variant** — docs only say "70% less" without base numbers
- **Whether Gemma 4's built-in `<|channel>thought<channel|>` reasoning channel is preserved under LoRA** — finetune may overwrite or break it, worth testing
- **Current Molmo 2 Unsloth status** — assumed not supported but wasn't specifically checked via issues / PRs
- **Whether video → multi-image dataset conversion preserves enough temporal signal** — this is the core methodology question and has no documented prior art

## Connections

- [Unsloth entity](../wiki/entities/unsloth.md) — the distilled entity page
- [VLM computer-use comparison (first pass)](../wiki/studies/vlm-computer-use-comparison.md) — the baseline any finetune study is measured against
- [Gemma 4 entity](../wiki/entities/gemma-4.md) — the target base model
- [Molmo 2 entity](../wiki/entities/molmo-2.md) — not the target, but the first-pass loser that motivated the idea
