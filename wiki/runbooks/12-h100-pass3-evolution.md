---
title: "Runbook 12 — H100 Pass-3 GEPA Evolution + Cross-Model Ceiling"
type: runbook
tags: [runbook, h100, gepa-adk, evolution, molmo2, gemma-4, programmatic-scorer, pass-3]
created: 2026-04-11
updated: 2026-04-11
prerequisites: [04-vllm-serving, 10a-prerequisite-verifications]
estimated_time: "3-4 hours pod time"
hardware: "H100 80GB"
---

# Runbook 12 — H100 Pass-3 GEPA Evolution + Cross-Model Ceiling

Scale the 4090-validated methodology to H100/H200. Five workstreams (updated 2026-04-13 with 4090 findings):

1. **Qwen2.5-VL-7B in video mode** — THE #1 EXPERIMENT. Blocked on 4090 (19K video tokens overflow 24 GB). Trivial on H200. Could replace the entire hybrid pipeline.
2. GEPA prompt evolution on Molmo 2-8B
3. GEPA prompt evolution on Gemma 4-26B A4B MoE
4. Full 20-task evaluation of all best prompts via programmatic scorer
5. Hybrid OCR+VLM pipeline on 20 tasks

**All local. No GCP APIs.** Critic = programmatic scorer (deterministic, grounded). Reflection = Ollama gemma3:27b-ctx16k (requires `num_ctx=16384` Modelfile variant — default 4K truncates 12-item reflection prompts).

> **2026-04-13 lessons that modify this runbook:**
> - MARINE hallucination filtering (prompt-grounding variant) **does not work** — injecting OCR text into VLM prompts makes hallucination worse. Don't try it. The split-scoring approach (OCR scores separately from VLM) is correct.
> - DeepEval integration is done: `deepeval test run scripts/test_computer_use.py` runs in <1s with deterministic `ComputerUseCompositeMetric`. Use this for all evaluations.
> - Molmo 2-4B 20-task baseline established: **0.303 composite** (BROWSER 0.337, COMPUTER 0.269, 4.0 hallucinations/clip). This is the number to beat.
> - UI-TARS-1.5-7B (GUI agent model) **failed** on description tasks (0.000 composite, 26 hallucinations/clip). Do not test it — agent models ≠ description models.

## Prerequisites

- H100 80GB pod with vLLM + Ollama installed (see [runbook 02](02-runpod-pod-bootstrap.md))
- `gepa-adk >= 2.1.0` installed
- `scripts/adk_molmo_compat.py` available (for Molmo 2 targets)
- Fresh psai chunks regenerated (see [runbook 03](03-dataset-sampling.md) / `scripts/regen_psai_chunks.py`)
- Custom vLLM image with transformers >= 5.5 for Gemma 4 (`pip install --upgrade transformers` in container)

## VRAM budget (H100 80GB)

| Config | Model VRAM | Ollama Reflection | Free |
|---|---:|---:|---:|
| Molmo 2-8B (BF16) + Ollama gemma3:27b | ~20 GB | ~18 GB | ~42 GB |
| Molmo 2-8B (BF16) + Gemma 4-31B dense reflector (on vLLM port 8200) | ~20 GB + ~62 GB | — | Tight, may need TP=2 for Gemma 4 |
| Gemma 4-26B A4B (BF16) + Ollama gemma3:27b | ~50 GB | ~18 GB | ~12 GB |
| Gemma 4-26B A4B (AWQ-4bit) + Ollama gemma3:27b | ~15 GB | ~18 GB | ~47 GB |

**Recommended**: AWQ-4bit Gemma 4 + Ollama gemma3:27b-ctx16k. Leaves massive headroom.

On H200 (141 GB): everything fits simultaneously. See [runbook 13](13-h200-platform-setup.md) for per-model commands.

## Workstream 0: Qwen2.5-VL-7B in video mode (RUN FIRST)

**This is the highest-priority experiment.** Qwen2.5-VL-7B is olmOCR's base model (95.7% DocVQA OCR) AND supports native video. If it scores > 0.431 on our psai clips in video mode, it replaces the entire hybrid pipeline with one model.

**Why it was blocked on 4090**: ADK sends video as inline base64, which Qwen2.5-VL's tokenizer expands to ~19,261 tokens regardless of video size. `max_model_len=4096` or even `16384` overflows. Needs `max_model_len=32768` → ~30 GB total → trivial on H100/H200.

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.40 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --trust-remote-code --enforce-eager \
  --port 8100
```

Then run:
```bash
MOLMO_MODEL="hosted_vllm/Qwen/Qwen2.5-VL-7B-Instruct" TEMPERATURE=0.0 LABEL="qwen25vl_video" \
  python scripts/run_fresh_eval.py
```

**Success threshold**: composite > 0.431 (hybrid pipeline baseline). If it passes, also run at t=0.3 and t=0.7 to find optimal temperature (Gemma 4's bigger encoder preferred t=0.7; Qwen2.5-VL's may too).

**If it fails**: proceed to workstreams 1-4 with the existing hybrid pipeline architecture.

**Note on `/v1/files` endpoint**: Alberto's PR ([vllm-project/vllm#39003](https://github.com/vllm-project/vllm/pull/39003)) adds file upload to avoid base64 bloat. Upload works but video processing crashes with a dtype mismatch (`query and key must have the same dtype`). On H100/H200, this PR is **not needed** — `max_model_len=32768` accommodates the 19K token inline base64 video directly. If you want to test the PR anyway (cleaner API), rebuild from the `feat/files-on-latest-main` branch which is rebased onto upstream/main with the dtype fix (#38922) — the rebuild needs CUDA toolkit (available on the pod, not on the local 4090). See [vLLM /v1/files entity](../entities/vllm-files-endpoint.md) for details.

## Workstream 1: GEPA on Molmo 2-8B

### Step 1.1 — Serve Molmo 2-8B

```bash
vllm serve allenai/Molmo2-8B --dtype auto \
  --max-model-len 8192 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.40 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --trust-remote-code --enforce-eager \
  --port 8100
```

`gpu_memory_utilization=0.40` on 80GB = 32GB → Molmo 2-8B needs ~20GB → 12GB KV headroom. Leaves ~48GB for Ollama.

### Step 1.2 — Warm Ollama gemma3:27b-ctx16k

```bash
# Create the 16K-context variant if not already done
ollama create gemma3:27b-ctx16k -f - <<EOF
FROM gemma3:27b
PARAMETER num_ctx 16384
EOF

# Warm with long keep-alive
curl -X POST http://127.0.0.1:11434/api/generate \
  -d '{"model":"gemma3:27b-ctx16k","prompt":"warm","stream":false,"keep_alive":"6h"}'
```

### Step 1.3 — Run evolution

```bash
cd /workspace/molmo-video-analyzer-kt

# Full-scale: 12 train / 8 val / 5 iter / patience 3
# Seed from the 4090 winner (app_focused) instead of forensic_v3
SEED_FROM_RUN=raw/gepa-pass3/full_run_20260412T021218Z.json \
GEPA_SEED=42 \
python scripts/run_gepa_molmo_pass3_full.py
```

**Expected wall time**: ~60 min (each iteration ~12 min: 5 min reflection + 7 min VLM eval + critic scoring is instant with programmatic scorer)

**What to look for**:
- Does gemma3:27b-ctx16k produce real prompt mutations (not worked examples)?
- Does valset improve monotonically like run 3 on the 4090?
- Is the evolved instruction structurally different from the 4090 run's winner?

### Step 1.4 — Evaluate best prompt on full 20 tasks

```bash
MOLMO_MODEL="hosted_vllm/allenai/Molmo2-8B" \
LABEL="8B_evolved" \
python scripts/run_fresh_eval.py
```

Compare to the 4090 4B baseline: 0.341 composite at `app_focused` t=0. If 8B + evolved prompt beats this, the 4B≥8B finding from the 4090 was VRAM-constrained, not fundamental.

## Workstream 2: GEPA on Gemma 4-26B A4B

### Step 2.1 — Serve Gemma 4

```bash
# Use the custom vLLM image with transformers 5.5.3
# OR install transformers upgrade in the pod's vLLM environment
pip install --upgrade transformers  # inside the vLLM container

vllm serve cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit --dtype auto \
  --max-model-len 4096 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.40 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --trust-remote-code --enforce-eager \
  --port 8100
```

### Step 2.2 — Run evolution

Same as Molmo but no compat shim needed (Gemma 4 accepts system messages). Modify `run_gepa_molmo_pass3_full.py`:
- Change `MolmoFriendlyLiteLlm` → `LiteLlm`
- Change model to `hosted_vllm/cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`
- Seed from `app_focused` prompt (the sweep winner for Gemma 4 on the 4090)
- Set `temperature=0.7` (Gemma 4's optimal, different from Molmo's t=0)

**Key question**: Does GEPA find anything beyond `app_focused` for Gemma 4? The 4090 sweep already showed `app_focused` at t=0.7 = 0.379 composite. If evolution adds +0.05-0.10 on top of that, the total Gemma 4 ceiling approaches 0.43-0.48 — a meaningful gap over Molmo's 0.34.

### Step 2.3 — Evaluate best prompt on full 20 tasks

```bash
MOLMO_MODEL="hosted_vllm/cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit" \
TEMPERATURE=0.7 \
LABEL="gemma4_evolved" \
python scripts/run_fresh_eval.py
```

## Workstream 3: Cross-model comparison on 20 tasks

After both evolutions, evaluate ALL model × prompt × config combinations on the full first-pass 20-task manifest:

| Run | Model | Prompt | Temp |
|---|---|---|---:|
| molmo4b_baseline | Molmo 2-4B | app_focused | 0.0 |
| molmo8b_baseline | Molmo 2-8B | app_focused | 0.0 |
| molmo8b_evolved | Molmo 2-8B | evolved (from WS1) | 0.0 |
| gemma4_baseline | Gemma 4-26B A4B | app_focused | 0.7 |
| gemma4_evolved | Gemma 4-26B A4B | evolved (from WS2) | 0.7 |

Score all with `scripts/programmatic_scorer.py`. This produces the definitive cross-model table.

## Integration with the programmatic scorer

The 4090 runs used `llama3:8b` as the GEPA critic — which was gameable and high-variance. The programmatic scorer is the fix, but it's a Python function, not an `LlmAgent`.

**Two options for H100**:
1. **Simple**: keep `llama3:8b` critic in the GEPA loop for proposal generation, but score the final winner with `programmatic_scorer.py` separately. Evolution quality depends on the LLM critic, but the final evaluation is grounded.
2. **Clean**: wrap `programmatic_scorer.py` as a custom gepa-adk `Scorer` protocol implementation. Requires writing a `ProgrammaticScorer` class with `score()` and `async_score()` methods that call `score_clip()` directly. This makes the evolution loop itself deterministic and uncheateable.

Option 2 is better but requires ~50 lines of adapter code. Worth building on the pod before launching the evolution runs.

## Workstream 4: Hybrid OCR+VLM pipeline with olmOCR

The ceiling study identified text reading as the binding constraint. [olmOCR](../entities/olmocr.md) (`allenai/olmOCR-2-7B-1025`) operates at 1288px — 3.3× Molmo's resolution — and is specifically trained to read document text. The hybrid pipeline uses olmOCR for text + Gemma 4 for actions.

### Step 4.1 — Extract keyframes from psai chunks

```bash
# Extract 1 frame per second from each chunk (60 frames per 60s clip)
for chunk in raw/datasets/psai-first-pass/chunks/*_chunk00.mp4; do
  uid=$(basename "$chunk" _chunk00.mp4)
  mkdir -p raw/datasets/psai-first-pass/keyframes/$uid
  ffmpeg -i "$chunk" -vf "fps=1" -q:v 2 \
    raw/datasets/psai-first-pass/keyframes/$uid/frame_%03d.jpg
done
```

### Step 4.2 — Run olmOCR on all keyframes

```bash
pip install olmocr  # or serve via vLLM on port 8200

# Process each frame → JSON with extracted text
python scripts/run_olmocr_keyframes.py \
  --keyframes-dir raw/datasets/psai-first-pass/keyframes/ \
  --out-dir raw/datasets/psai-first-pass/ocr_text/
```

Script to write: `scripts/run_olmocr_keyframes.py` — loads olmOCR FP8, processes each frame, outputs JSON per frame with extracted text blocks and their approximate positions.

### Step 4.3 — Run Gemma 4 on the same clips (for action descriptions)

Already done in workstream 2. Reuse the Gemma 4 outputs from the `app_focused` t=0.7 config.

### Step 4.4 — Merge OCR text + VLM actions

```bash
python scripts/merge_ocr_vlm.py \
  --ocr-dir raw/datasets/psai-first-pass/ocr_text/ \
  --vlm-outputs raw/datasets/psai-fresh-test/best_config_outputs.json \
  --out raw/datasets/psai-first-pass/hybrid_outputs.json
```

Script to write: `scripts/merge_ocr_vlm.py` — for each clip, feeds the per-frame OCR text + the VLM action description into a local text LLM (Ollama llama3:8b or gemma3:4b) with a merge prompt that synthesizes them into a grounded step-by-step description.

### Step 4.5 — Score with programmatic scorer

```bash
python scripts/programmatic_scorer.py --inputs raw/datasets/psai-first-pass/hybrid_outputs.json
```

**Expected outcome**: the hybrid pipeline should dramatically improve app_recall (olmOCR reads window titles, URLs, button labels that VLMs can't) and reduce hallucinations (OCR text provides grounding the merge LLM can cross-reference). Target: composite > 0.5 (vs 0.379 VLM-only).

### VRAM notes for olmOCR

On H100 (80GB): olmOCR FP8 (~8 GB) + Gemma 4 AWQ (~15 GB) + Ollama merge LLM (~5 GB) = ~28 GB. Fits easily, all three can coexist.

On RTX 4090 (24GB): run sequentially. olmOCR FP8 first (8 GB), cache text outputs, then swap to Gemma 4 (22 GB). Merge step uses Ollama only (~5 GB).

**Can also try on 4090 right now** — sequential pipeline with container swaps. Each step is independent and caches its output.

## Success criteria (updated 2026-04-13)

- [ ] **Qwen2.5-VL-7B video mode composite > 0.431** (hybrid pipeline baseline) — THE make-or-break test
- [ ] Molmo 2-8B evolved prompt composite > 0.303 (4B 20-task baseline from 4090)
- [ ] Gemma 4 evolved prompt composite > 0.379 (4090 sweep best)
- [ ] Cross-model comparison on 20 tasks with programmatic scorer via `deepeval test run`
- [ ] Hybrid OCR+VLM pipeline composite > 0.50 (vs 0.431 current best)
- [ ] All evolved prompts archived in `wiki/prompts/`
- [ ] Wiki updated with H100/H200 findings

**Do NOT try**: MARINE prompt-grounding (tested, makes things worse), UI-TARS for description (tested, 0.000 composite), or injecting OCR text into VLM prompts (tested, increases hallucination).

## Connections

- [Capability-ceiling study](../studies/vlm-computer-use-capability-ceiling.md) — parent study, pass 3 section
- [Molmo 2 entity](../entities/molmo-2.md) — ceiling characterization, programmatic scorer data
- [Gemma 4 entity](../entities/gemma-4.md) — 4090 sweep data, GEPA deferred note
- [gepa-adk entity](../entities/gepa-adk.md) — lessons L1-L7 from the 4090 validation
- [Programmatic scorer](../../scripts/programmatic_scorer.py) — the ground-truth fitness function
- [GEPA full-scale runner](../../scripts/run_gepa_molmo_pass3_full.py) — the evolution harness (parameterized via env vars)
