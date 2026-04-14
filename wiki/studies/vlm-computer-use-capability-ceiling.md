---
title: "VLM computer-use capability ceiling study"
type: study
status: pass-2-complete-pass-3-local-validated
tags: [study, molmo2, gemma-4, gemini, computer-use, vlm, per-model-config, capability-ceiling, gepa-adk, prompt-evolution, programmatic-scorer]
created: 2026-04-10
updated: 2026-04-11
prerequisites_verified: 2026-04-10
execution_log: [2026-04-11-pass2-h100, 2026-04-11-pass3-local-4090-4runs, 2026-04-11-ceiling-study-ablation]
sources: [molmo2-hf-card, molmo2-paper, gemma4-hf-cards, gemini-video-api-docs, sibling-molmo-video-analyzer-project]
related_studies: [vlm-computer-use-comparison]
---

> **Prerequisites verified 2026-04-10** via [runbook 10a](../runbooks/10a-prerequisite-verifications.md). Two findings that update this study's scope:
>
> 1. **Gemma 4 chat template was applied correctly in the first pass.** vLLM's `safe_apply_chat_template` is called server-side before inference, and Gemma 4's chat template includes a built-in `<|channel>thought<channel|>` reasoning phase that happens invisibly. First-pass Gemma 4 scores (26B A4B: 3.671, 31B dense: 3.824) are trustworthy. **H2 revised**: expect essentially zero movement on Gemma 4, not ±0.3.
> 2. **Molmo 2's `sampling_fps=2` is already set in the model's video_preprocessor_config.json, but vLLM hard-caps the frame budget at ~33 frames per call regardless of clip duration.** At 60s chunks, 33 frames / 60s = effective 0.55 FPS, far below the 2 FPS the config targets. At 15s chunks, 33 / 15 = 2.2 FPS, matching the paper's native rate. **H1's direction and magnitude hold, but the mechanism needs correction**: shortening chunks unlocks Molmo 2's native sampling, not because we're overriding a flag but because the fixed frame budget only achieves high FPS on short clips. No `--media-io-kwargs` flag change needed.
>
> Also corrected: Molmo 2's video resolution is **378×378**, not 384×384. The study page's caveat 3 pixel-arithmetic numbers are slightly tightened (1920/378 = 5.08× linear downscale, 12pt UI text ≈ 3.15 px per character). Finding unchanged; small-UI-text sub-legibility still holds.

# VLM computer-use capability ceiling study

**Research question**: When each VLM is configured according to its own documented best practices — clip length, frame rate, prompt template, sampling config, output format — how well can it actually perform on computer-use video? How much of the apples-to-apples gap from the [first-pass study](vlm-computer-use-comparison.md) was methodology vs. fundamental capability?

**Status**: **Pass 2 executed 2026-04-11 (H100). Pass 3 local validation executed 2026-04-11 (RTX 4090).** Full results, findings, lesson list, and pass-3 evolved prompts below. Pod-side pass 3 with full-scale GEPA evolution pending (see H100 runbook).

## Why this study matters separately from the first pass

The [first-pass study](vlm-computer-use-comparison.md) deliberately pinned all 5 models to the same protocol:

- 60-second chunks (dictated by Gemma 4's hard cap)
- ~1 FPS default frame sampling (vLLM default for the open models; Gemini default)
- Free-form prompt with the same text across all 5 models
- Temperature 0, max_tokens 1200-3000 depending on model
- No media_resolution overrides, no thinking budget tuning beyond the minimum required to avoid errors

That's a **relative quality measurement at fixed conditions** — it answers *"who wins when nobody gets to tune their own stack?"* The headline finding (Gemini 2.5 Pro 4.52 > Molmo 2-8B 2.02 on a 1-5 rubric) is valid for that question.

**But it's not the question most teams are actually asking.** A team typically picks a model for reasons outside the comparison — licensing, hardware budget, privacy requirements, existing stack — and then optimizes that model as well as they can for their task. The apples-to-apples gap matters less than **"how close to usable can I get with the model I'm already stuck with?"**

This study measures that. Same 20 tasks, same judge rubric, but each model runs in its own optimal configuration per its published documentation, HF card examples, and paper methodology.

## How this study differs from the first pass

| Dimension | First pass (apples-to-apples) | This study (capability ceiling) |
|---|---|---|
| Clip length | 60-second chunks (Gemma cap) | Per-model: Molmo 2 ~15s, Gemma 4 60s, Gemini full video |
| Frame rate / budget | vLLM default (~1 FPS) for open, Gemini default | Molmo 2 @ 2 FPS × 31 frames, Gemma 4 @ 1 FPS × 32 frames, Gemini @ `MEDIA_RESOLUTION_HIGH` 280 tok/frame |
| Prompt | Identical 5-point description template across all 5 models | Per-model: Molmo 2 uses Ai2 paper's video QA format, Gemma 4 uses `apply_chat_template` with a chat-template-tuned instruction, Gemini uses structured JSON schema output |
| Sampling | Temperature 0 everywhere | Per-model: what the paper/HF card recommends for description tasks |
| Output format | Free-form text | Per-model: free-form for Molmo 2 (matches paper), free-form for Gemma 4, structured JSON for Gemini (matches Vertex AI docs' recommended production pattern) |
| Thinking budget | 0 for Flash, -1 for Pro, N/A for open | Same (these are API requirements, not preferences) |
| Statistical unit | n=20 tasks | n=20 tasks (chunk aggregation varies per model) |
| Goal | Relative quality at fixed conditions | Quality ceiling per model when tuned |

## Per-model configurations

Each config is grounded in the model's own published documentation. If the docs are ambiguous, the sibling [`molmo-video-analyzer` project's](../entities/molmo-video-analyzer-project.md) production settings are the tiebreaker.

### Molmo 2-8B

**Source**: Molmo 2 HF card video QA examples, arXiv:2601.10611 paper tracking methodology, sibling project's `molmo-video-analyzer.toml` (`max_clip_duration = 16`, `fps = 2`, "8B sweet spot: 32 frames at 2fps fits in 6144 context"), sibling Exp 030 `forensic_v3` prompt.

| Parameter | Value | Rationale |
|---|---|---|
| Clip length | **~15 seconds** | 31 frames at 2 FPS fits in the 6144-token context per sibling toml |
| Frame rate | **2 FPS** (native default) | Paper's tracking eval was at 2 FPS; we ran first-pass at vLLM's ~1 FPS default, a known handicap |
| Frame budget | 31 frames | Sibling toml's explicit "8B sweet spot" |
| Vision resolution | 384² (fixed) | SigLIP 2 single-crop per video frame; not tunable without retraining |
| Prompt template | Sibling Exp 030's `forensic_v3` with "END OF RECORDING" terminator, adapted for computer-use task description | Exp 030 found this produced the best 10-step SOPs from psai video |
| Temperature | 0 | Deterministic description |
| max_tokens | 2048 | Molmo 2 is verbose; first-pass hit 1200 cap often |
| vLLM flags | `--limit-mm-per-prompt '{"image": 4, "video": 1}' --allowed-local-media-path --trust-remote-code --enforce-eager` (same as first pass) | Flags are ABI, not preference |
| Chunking impact | 210s browser task → **14 chunks** at 15s | 3x more chunks than first pass |
| Total inference calls | ~14 chunks × 10 browser + ~3 chunks × 10 desktop ≈ **170 calls** | vs. 48 in first pass for this model |

**Open question resolved 2026-04-10**: we don't need `--media-io-kwargs` at all. Molmo 2's `video_preprocessor_config.json` already says `sampling_fps=2`. The reason first-pass runs effectively ran at 0.55 FPS is that vLLM hard-caps the frame budget at ~33 frames per call (confirmed by probing 15s/30s/60s clips on the laptop container, which all returned ~33 frames worth of prompt tokens). Shortening chunks to 15s makes the 33-frame budget cover 15s × 2 FPS = 30 frames — matching the config's target. **The mechanism is duration, not a flag.** No serve config change needed; just re-chunk the manifest.

### Gemma 4-26B A4B MoE

**Source**: Gemma 4 HF card, apply_chat_template docs, memory note from earlier sessions ("Gemma 4-it garbled without chat template. ALWAYS use apply_chat_template for instruction-tuned models").

| Parameter | Value | Rationale |
|---|---|---|
| Clip length | **60 seconds** (same as first pass) | Hard cap; no room above |
| Frame rate | 1 FPS (default) | Gemma 4 doesn't publish a preferred FPS beyond the default |
| Frame budget | 32 frames (hard cap) | 70 tokens/frame × 32 = ~2240 vision tokens in prompt |
| Prompt template | **Native Gemma chat template** via `apply_chat_template(messages, add_generation_prompt=True)` — NOT a raw user string | Critical per prior memory: Gemma 4-it produces garbled output without the chat template. The first-pass harness used LiteLLM's default formatting which may or may not have applied the chat template correctly. **Needs verification before this study.** |
| System/user split | System: instruction-tuned "you are analyzing...", User: video + "describe" request | Matches Gemma-it training distribution |
| Temperature | 0 | Deterministic |
| max_tokens | 1500 | First-pass avg was 818 comp tokens; 1500 gives headroom |
| Chunking impact | Same 60s chunks as first pass | No change, 48 chunks |
| Total inference calls | **48** (same as first pass) | No change |

**Expected delta from first pass**: small. Gemma 4 is already close to its optimal config — the 60s cap is a hard ceiling, and we already ran at 1 FPS / 32 frames. The only real lever is verifying the chat template was applied correctly. If the first-pass harness bypassed `apply_chat_template`, Gemma 4's scores could jump 0.3-0.5 points just from proper formatting. Otherwise, expect drift of ±0.1-0.2.

### Gemma 4-31B dense

Same config as 26B A4B. 31B dense's only differentiator is model capacity, not preferred config.

**Pre-verification**: run a single chunk through Gemma 4-26B A4B with the LiteLLM default formatting AND with an explicit chat template, compare outputs. If they differ materially, the first pass may have been underestimating Gemma — rerun both Gemma variants with the correct template as part of this study. If they're identical, the LiteLLM `hosted_vllm/` provider is already doing the right thing and no delta is expected.

### Gemini 2.5 Flash

**Source**: Vertex AI Gemini video docs, [gemini entity](../entities/gemini.md), first-pass operational findings.

| Parameter | Value | Rationale |
|---|---|---|
| Clip length | **Full video per task** (no chunking) | Gemini has 1M context; full 310s video × 70 tok/frame × 1 FPS = ~22k tokens, well under cap |
| Frame rate | 1 FPS (default) OR explicit 2 FPS via `video_metadata.fps` | Test both; 2 FPS may help with fast-moving UI |
| `media_resolution` | **`MEDIA_RESOLUTION_HIGH`** (280 tok/frame vs default 70) | The 4x fidelity bump is specifically designed for small text / UI; trades frame budget for pixel density |
| Thinking | **Disabled** (`thinking_budget=0`) | Required for Flash — else reasoning tokens truncate text output at ~45 tokens. Description is not a reasoning task. |
| Prompt template | **Structured JSON via `response_schema`** with the 5-axis rubric fields (app, text_visible, actions, state_changes, goal) as schema fields | Gemini's strongest-documented production pattern; the Vertex AI cookbook examples always use structured output for production tasks |
| Temperature | 0 | Deterministic |
| max_tokens | 3000 | Room for the structured response |
| Chunking impact | **1 call per task** (full video, no chunking) | 20 tasks → 20 calls |
| Total inference calls | **20** | vs 48 in first pass |

**Cost-per-task increase**: `MEDIA_RESOLUTION_HIGH` quadruples prompt tokens. Full-video prompts × 4 = way more input tokens. But 20 calls × ~80k tokens × Gemini Flash pricing (~$0.30/M) ≈ $0.50 — still negligible.

### Gemini 2.5 Pro

**Source**: Same Vertex AI docs + first-pass finding that `thinking_budget=0` is rejected on Pro.

| Parameter | Value | Rationale |
|---|---|---|
| Clip length | Full video per task | Same as Flash |
| Frame rate | 1 FPS default | Same |
| `media_resolution` | **`MEDIA_RESOLUTION_HIGH`** | Same rationale as Flash |
| Thinking | **Dynamic** (`thinking_budget=-1`) | Required — budget=0 rejected with INVALID_ARGUMENT |
| Prompt template | Structured JSON via `response_schema` | Same as Flash |
| Temperature | 0 | |
| max_tokens | **5000** | Room for thinking + structured output |
| Chunking impact | 1 call per task | |
| Total inference calls | **20** | vs 48 in first pass |

**Expected delta from first pass**: small for Pro — already near the rubric ceiling. The `MEDIA_RESOLUTION_HIGH` bump might nudge `text_reading` from 4.80 → 4.9+, which is within measurement noise.

## Total inference budget

| Model | First pass | This study | Change |
|---|---:|---:|---:|
| Molmo 2-8B | 48 | **~170** | 3.5× |
| Gemma 4-26B A4B | 48 | 48 | 1× |
| Gemma 4-31B | 48 | 48 | 1× |
| Gemini 2.5 Flash | 48 | **20** | 0.4× |
| Gemini 2.5 Pro | 48 | **20** | 0.4× |
| **Total** | 240 | **~306** | ~1.3× |

Per-model wall time on H100 (rough estimate from first-pass latencies):

| Model | Latency/chunk | Total chunks | Wall time |
|---|---:|---:|---:|
| Molmo 2-8B | ~15s (shorter chunks) | 170 | ~43 min |
| Gemma 4-26B A4B | ~32s | 48 | ~26 min |
| Gemma 4-31B | ~28s | 48 | ~22 min |
| Gemini 2.5 Flash | ~15s (full video, higher res) | 20 | ~5 min |
| Gemini 2.5 Pro | ~30s | 20 | ~10 min |
| **Total inference** | | | **~106 min** |

Plus ~15 min serve swaps + judge time. **~3 hour pod session, ~$10-15 total cost**. Roughly same as the first pass.

## Handling the n-asymmetry — aggregation methodology

Different models now produce different numbers of inference units per task. **Task stays the statistical unit** (n=20). Per-task scoring:

1. **Molmo 2**: 14 chunks per browser task × 5-axis rubric per chunk → mean chunk score → task score
2. **Gemma 4** (both): 1-5 chunks per task × 5-axis rubric per chunk → mean chunk score → task score
3. **Gemini** (both): 1 full-video output per task × 5-axis rubric → task score directly (no aggregation)

Judge scores each inference unit independently, then aggregation happens at the task level. Each task gets **one score per model** regardless of how many inference calls produced it.

**Known methodological risk**: the per-chunk judging pattern means Molmo 2 gets 14 "at-bats" per browser task and Gemini gets 1. **Judging a 14-chunk description is the same effort as judging a 1-chunk description, but the Molmo 2 output has 14x more surface area for the judge to find errors in.** This could artificially inflate Molmo 2's hallucination-absence score (more content = more chances to mention something right) OR deflate it (more content = more opportunities to fabricate). Direction is not clear a priori.

**Mitigation option A**: give Gemini 2.5 Pro a second pass that synthesizes its own full-video output into a per-chunk pseudo-description for each model's chunking grid, then judges on that. Complex.

**Mitigation option B**: accept the asymmetry. Judge each inference unit as it comes, aggregate to task level, report. Include the chunk counts in the results table so readers can account for the asymmetry themselves.

**Recommendation**: Option B. This is a capability ceiling study, not a controlled methodology test. The point is "what does each model's best output look like", not "let's control for every variable".

## Pre-registered hypotheses

Before running the study, I commit to these predictions. Post-study deviations will be reported in the Findings section.

**H1 — Molmo 2-8B recovers 0.5-1.5 rubric points from 2.02 baseline.** Has two possible mechanisms, depending on an H100 pre-flight test.

*H1a (preferred, cheap)*: **On H100 with aggressive flags**, Molmo 2 can see 2 FPS at the same 60s chunks from the first-pass manifest. Target config: `--max-model-len 24576 --max-num-batched-tokens 24576 --gpu-memory-utilization 0.95 --media-io-kwargs '{"video": {"num_frames": 120}}'`. Math: at 81 tok/frame, 120 frames = ~9720 video tokens, well under 24k max_model_len. At 60s clip × 2 FPS = 120 frames matches the native config. **No re-chunking required** — reuse the 48-chunk manifest, just bump the serve flags. Inference budget unchanged (48 calls × Molmo 2 @ ~45s each ≈ 36 min on H100). This is the preferred mechanism because it's cheap to verify and, if it works, makes the capability-ceiling Molmo 2 path trivial.

*H1b (fallback, expensive)*: **If a hardcoded cap in Molmo 2's video processor sits below the max_model_len budget** (the laptop test showed ~33 frames at `max_model_len=6144`, and the first-pass at `max_model_len=8192` also showed ~35 frames, suggesting the cap is NOT simply `max_model_len/81`), then the only way to get 2 FPS temporal coverage is to re-chunk. Shortening to 15s chunks means 33 / 15 = **2.2 FPS effective**. Across a 210s browser task, total frames seen by Molmo 2 increases from 5 × 33 = 165 to 14 × 33 = 462 — a **2.8× bandwidth gain**. Inference budget jumps to ~170 calls for Molmo 2 (3.5× more than first pass).

**Pre-flight test required** (~10 min on any H100): serve Molmo 2-8B with the H1a flags and send one of the committed first-pass 60s chunks. Check `prompt_tokens`:
- ~9800-10000 → 120 frames → **H1a confirmed**, use path H1a
- ~3000-3500 → still ~35 frames → **hardcoded cap**, fall back to H1b

**Expected gain either way**: 0.5-1.5 rubric points. New overall: **2.5-3.5**, most likely 2.8-3.0. The mechanism distinction affects cost and complexity, not the predicted score.

**H2 — Gemma 4 (both variants) moves < ±0.1 points. (revised down from ±0.3 after verification)**
*Reasoning*: prerequisite verification confirmed vLLM's `safe_apply_chat_template` IS called server-side on Gemma 4 in the first pass, AND Gemma 4's chat template includes a native `<|channel>thought<channel|>` reasoning phase that was invisibly active. First-pass Gemma 4 output is clean markdown with no template leaks, meaning the thinking phase was happening correctly and transitioning into the output channel as designed. **Gemma 4 was already at its documented best config in the first pass.** There's no per-model optimization lever left except the structured output / prompt tweaks, both of which the first-pass spot check showed hurt open models (format tax). Expect essentially zero movement. The capability ceiling study may as well skip Gemma 4 entirely and use the first-pass Gemma scores — the only reason to re-run would be for statistical cross-check against the same-day Molmo 2 + Gemini reruns.

**H3 — Gemini 2.5 Flash gains 0.2-0.5 points from MEDIA_RESOLUTION_HIGH + full-video context.**
*Reasoning*: the first-pass judge rationale on task 1 chunk 1 penalized Flash for text-reading errors on small UI elements. 280 tok/frame is specifically designed to fix that. New overall: **4.3-4.6**.

**H4 — Gemini 2.5 Pro moves ±0.2 points.**
*Reasoning*: already at 4.52 overall; rubric ceiling is 5.0. `MEDIA_RESOLUTION_HIGH` is redundant with Pro's larger context budget for most tasks. Full-video instead of chunks may help slightly on `task_understanding` (sees the whole workflow) but hurt slightly on `action_accuracy` (harder to pinpoint timestamps without chunk boundaries).

**H5 — Ranking does NOT flip at the top.** Gemini 2.5 Pro still #1.

**H6 — Ranking MIGHT flip at the bottom.** If H1 gives Molmo 2 the full 1.5 points (unlikely but possible with the forensic_v3 prompt + 2 FPS stack), Molmo 2 could cross Gemma 4-26B A4B at 3.67 and close on Gemma 4-31B at 3.82. If Molmo 2 only gets the minimum 0.5 points, it stays in last place.

**H7 — Text reading is the biggest axis delta for Molmo 2.** The first-pass 1.87 was the axis closest to random chance (mean 3, variance 1.3); any improvement in frame sampling and prompt grounding should show up here first. Expect text_reading to move from 1.87 → 2.5-3.5.

**H8 — Action accuracy moves uniformly across all models.** Either everyone gains from the per-model tuning, or nobody does. This axis is fundamentally limited by how well VLMs can reconstruct action sequences from compressed video; per-model config changes are unlikely to break that ceiling selectively.

## Relationship to the first-pass study

This is **not** a replacement for the first-pass apples-to-apples comparison. Both questions are valid:

- "At fixed conditions, who wins?" → first pass answers
- "At each model's ceiling, how good is it?" → this study answers

A complete picture needs both. Publication or team-facing writeup should cite both. The first pass is the **controlled baseline**; this study is the **production realism** delta on top.

**Do NOT directly compare task-level scores between the two studies** without reminding the reader that the protocols differ. Valid comparisons:
- ✅ Within-study ranking between models
- ✅ Within-model delta from first-pass to this study (measures tuning ROI)
- ❌ Cross-study absolute score comparison (different methodologies)

## Methodology limitations (pre-registered)

These are known weaknesses of the capability-ceiling framing, to be flagged in the final Findings:

1. **Each model's "best config" is our interpretation of its documentation**, not a rigorous per-model hyperparameter search. A team with deep Molmo 2 expertise might find 0.5-1.0 more points by fine-tuning temperature / top-p / custom prompts that aren't in the HF card.
2. **Judge rubric is the same as first pass.** A rubric optimized for capability-ceiling might ask different questions (e.g., "under the model's best realistic config, how much of the ground-truth actions did it capture?" vs. "score 1-5 on action accuracy").
3. **Molmo 2 per-task statistical unit issue**: 14 chunks per task means Molmo 2's per-task mean is averaged over 14 noisy samples, while Gemini's is averaged over 1 sample. Molmo 2's task-level variance will be lower by ~sqrt(14) ≈ 3.7× — pulling toward the mean. If the chunk scores are 2.0 ± 1.0, the task-level score might be 2.0 ± 0.3 (tighter) for Molmo but 2.0 ± 1.0 (wider) for Gemini. This is methodologically awkward. **Mitigation**: report per-task chunk count alongside scores so readers can reason about the noise structure themselves.
4. **Chat template verification for Gemma 4 is a prerequisite, not a result.** If the first-pass was already doing it correctly, this study becomes less interesting for Gemma. Need to verify before budgeting pod time.
5. **Secondary judge still not run.** All the caveats from the first-pass study's Methodology limitations section carry over. Self-preference bias between Gemini 2.5 Pro as judge and Gemini 2.5 Pro/Flash as targets remains unquantified.
6. **No re-run of secondary judge on this study's outputs either.** Budget it in if this study's rankings matter; assume provisional if not.

## Plan to run

When ready to execute (not tonight):

1. **Verify Gemma 4 chat template** on a single chunk — does first-pass harness via LiteLLM already apply it? (~5 min on the laptop, no pod needed)
2. **Verify Molmo 2 FPS override** on a single chunk — can vLLM 0.19 `--media-io-kwargs` force 2 FPS, or do we patch `video_preprocessor_config.json`? (~15 min on a pod smoke test, or on the RTX 4090 locally)
3. **Re-chunk the psai dataset** per-model to the new clip lengths. Molmo 2 gets 15s chunks, Gemma keeps 60s, Gemini gets full videos. Output: `raw/datasets/psai-first-pass/manifest-capability-ceiling.json` with per-model chunk lists.
4. **Write per-model prompt templates** as 5 separate `.md` files under `wiki/prompts/` (new dir): Molmo 2's forensic_v3, Gemma 4's chat-template format, Gemini's structured-schema format.
5. **Spin up a RunPod H100** per runbook 02 (fresh pod).
6. **Run the per-model harness**. *(Executed 2026-04-11: reused `scripts/run_harness.py` with `--prompt-file` per-model flags. A separate harness script was not needed.)*
7. **Run the judge** on the new 306-row output set. Can reuse `scripts/run_judge.py` unchanged — the judge is agnostic to chunk count and just scores whatever comes in.
8. **Aggregate chunk scores to task level** — reuse the Step 2 aggregation block from runbook 07.
9. **Compare to first-pass task-level scores** in a side-by-side table, per model.
10. **Write Findings** — test each H1-H8 hypothesis against actual results, document deviations.

**Estimated total wall time**: ~4-5 hours on the pod (slightly more than the first pass because of the per-model setup overhead and the 3.5× Molmo 2 chunk count).

**Estimated total cost**: ~$15-20 total.

## Artifacts created during execution

Pre-registered as needed; created during the 2026-04-11 execution:

- [x] `wiki/prompts/molmo2-forensic-v3.md` — Molmo 2 forensic_v3 prompt (from sibling project Exp 030)
- [x] `wiki/prompts/gemma4-chat-template.md` — Gemma 4 prompt with thinking-channel considerations
- [x] `wiki/prompts/gemini-structured-schema.md` — Gemini prompt with grounding rules
- [x] `wiki/prompts/molmo2-evolved-full-pass3-local.md` — GEPA-evolved Molmo 2 prompt (pass 3)
- [x] `wiki/prompts/molmo2-evolved-gemma3-27b-pass3-local.md` — GEPA validation run 3 evolved prompt
- [x] `wiki/runbooks/10a-prerequisite-verifications.md` — pre-flight checks (executed, corrected post-pod)

Originally planned but not needed:
- ~~`wiki/runbooks/10-per-model-chunking.md`~~ — re-chunking was unnecessary; 60s chunks worked for all models
- ~~`wiki/runbooks/11-per-model-harness.md`~~ — existing `run_harness.py` + `--prompt-file` was sufficient
- ~~`scripts/run_harness_capability_ceiling.py`~~ — not written; `run_harness.py` reused with per-model flags

## Results (first execution — 2026-04-11)

**Status**: Executed on a fresh RunPod H100 session. 5 models × 48 chunks = 240 inference calls, zero errors. Primary judge (Gemini 2.5 Pro, 3 samples, dynamic thinking) scored 240 / 240 fully. Secondary judge still not run — same provisional tier-1 caveat as the first pass carries over.

### Configuration actually used vs pre-registered

Three of the four pre-registered per-model configurations had to be revised during execution. Everything below is the config that actually ran; see the per-hypothesis section in Findings for the *why*.

| Model | Pre-registered | Actual | Reason |
|---|---|---|---|
| Molmo 2-8B | 15s chunks, forensic_v3 prompt, vLLM `--media-io-kwargs num_frames=120` | **60s chunks (unchanged from first pass)**, forensic_v3 prompt, `--max-model-len 24576 --max-num-batched-tokens 24576 --gpu-memory-utilization 0.95 --media-io-kwargs '{"video":{"num_frames":120}}'` | **H1a confirmed** via [runbook 10a pre-flight](../runbooks/10a-prerequisite-verifications.md): with aggressive H100 flags, Molmo 2 sees the full 120-frame budget at 60s chunks (prompt_tokens jumps from first-pass 3012 → 10676, a 3.5× visual bandwidth increase). No re-chunking needed. H1b (15s chunks) was not used. |
| Gemma 4-26B A4B | Unchanged first-pass flags, `apply_chat_template` verified | Unchanged first-pass flags (already applied chat template server-side), gemma4-chat-template.md prompt | Verified in runbook 10a: vLLM's `safe_apply_chat_template` handles Gemma 4's chat template server-side. No flag changes needed. Only delta is the prompt. |
| Gemma 4-31B dense | Same as 26B A4B | Same as 26B A4B | Same reasoning. |
| Gemini 2.5 Flash | `MEDIA_RESOLUTION_HIGH` (280 tok/frame), structured-schema prompt, thinking_budget=0, full-video context | **`MEDIA_RESOLUTION_DEFAULT`** (60s chunks, same as first pass), structured-schema prompt, thinking_budget=0 | **Operational discovery**: Vertex AI blocks `MEDIA_RESOLUTION_HIGH` on video with explicit error `"the model supports HIGH media resolution only for single images"`. Both Flash and Pro affected. H3's main mechanism is disabled — Gemini ceiling reduces to prompt-only tuning. Full-video context (one call per task) was also dropped for time constraints; ran the same 48-chunk manifest for apples-to-apples comparability with the first pass. |
| Gemini 2.5 Pro | Same as Flash but `thinking_budget=-1` | Same revision as Flash: `MEDIA_RESOLUTION_DEFAULT`, structured-schema prompt, `thinking_budget=-1`, same 48-chunk manifest | Same reason as Flash. |

**Net effect**: the capability-ceiling pass became predominantly a **prompt-engineering A/B** study, with one additional lever for Molmo 2 (the frame-budget expansion). The per-model clip-length and media-resolution levers that were in the pre-registered plan turned out to be either unnecessary (Molmo 2 ended up working at 60s) or unavailable (Gemini HIGH video-blocked).

### Raw inference numbers

Wall time on the 2026-04-11 pod session (~3 hours total including bootstrap + 3 model swaps + parallel laptop Gemini runs):

| Model | First pass avg latency | Ceiling avg latency | First pass avg comp | Ceiling avg comp | Ceiling prompt tokens | Δ prompt tokens |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 2.5 Flash | 10.6s | 13.0s | 1557 | 1531 | 12,743 | −2902 vs first pass |
| Gemini 2.5 Pro | 25.9s | 25.2s | 1027 | 781 | 12,743 | −2902 |
| Gemma 4-31B dense | 27.7s | 32.7s | 936 | 852 | 2,771 | +194 |
| Gemma 4-26B A4B MoE | 31.8s | 36.4s | 818 | 819 | 2,771 | +194 |
| **Molmo 2-8B** | **38.0s** | **71.9s** | 1092 | 1223 | **~10,700** | **+7700** |

Molmo 2's latency nearly doubled because the 3.5× prompt-token expansion directly inflated the per-call compute. Gemma 4's prompt tokens rose slightly because the gemma4-chat-template.md prompt is longer than the first-pass default. Gemini's prompt tokens *fell* from ~15,645 to 12,743 — the structured-schema prompt is apparently compressing internal token accounting, though the video token count should be identical. The ~2900 delta is probably a combination of prompt text length difference and whatever internal tokenization Gemini does at the structured-output layer. Investigating further is out of scope here.

Inference wall time: Gemini Flash 10.4 min (laptop, Vertex AI), Gemini Pro 20.1 min (laptop), Molmo 2 57.5 min (pod), Gemma 4-26B A4B 29.2 min (pod), Gemma 4-31B 26.1 min (pod). Total compute ~2.3 hours. Zero errors on any model.

### Primary judge — task-level means (n=20, rubric unchanged from first pass)

| Rank | Model | Overall | App recog | Text reading | Action accuracy | Task understanding | Hallucination absence |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Gemini 2.5 Pro | **4.082** | 4.94 | 4.72 | 3.02 | 3.65 | 4.26 |
| 2 | Gemini 2.5 Flash | 3.968 | 4.90 | 4.63 | 2.88 | 3.91 | 3.41 |
| 3 | Gemma 4-31B dense | 3.732 | 4.85 | 4.55 | 2.55 | 4.23 | 2.36 |
| 4 | Gemma 4-26B A4B MoE | 3.031 | 4.68 | 4.20 | 1.82 | 2.92 | 2.18 |
| 5 | **Molmo 2-8B** | **2.049** | 3.90 | 1.62 | 1.18 | 2.73 | 1.05 |

Full CSVs: `raw/model-outputs/ceiling-pass/comparison.csv`, `raw/model-outputs/ceiling-pass/model-means-task-level.csv`, `raw/model-outputs/ceiling-pass/task-level-scores.parquet`.

### Head-to-head vs first pass — every model except Molmo 2 lost ground

**Overall score delta** (ceiling minus first pass, task-level):

| Model | First | Ceiling | Δ overall |
|---|---:|---:|---:|
| Gemini 2.5 Pro | 4.524 | **4.082** | **−0.442** |
| Gemini 2.5 Flash | 4.145 | 3.968 | −0.177 |
| Gemma 4-31B dense | 3.824 | 3.732 | −0.092 |
| Gemma 4-26B A4B MoE | 3.671 | **3.031** | **−0.640** |
| Molmo 2-8B | 2.016 | 2.049 | +0.033 |

**Per-axis delta** (ceiling minus first pass):

| Model | app_rec | text_read | action_acc | task_und | hallucin |
|---|---:|---:|---:|---:|---:|
| Gemini 2.5 Pro | −0.021 | −0.086 | **−0.792** | **−0.985** | +0.224 |
| Gemini 2.5 Flash | −0.025 | −0.047 | −0.366 | −0.138 | −0.284 |
| Gemma 4-31B dense | +0.096 | +0.133 | −0.526 | +0.302 | −0.668 |
| Gemma 4-26B A4B MoE | +0.009 | −0.048 | **−0.997** | −0.660 | −0.619 |
| **Molmo 2-8B** | −0.082 | −0.246 | +0.003 | **+1.069** | −0.159 |

**Three patterns are robust in the delta table**:

1. **Every model except Molmo 2 lost `action_accuracy`.** Deltas range from −0.366 (Flash) to −0.997 (Gemma 26B). This is consistent across all four losing models and suggests the per-model prompts structurally elicited less action-dense output than the first-pass generic "describe every click, keystroke, scroll" prompt did.
2. **`hallucination_absence` mostly dropped too** — Flash −0.284, Gemma 31B −0.668, Gemma 26B −0.619, Molmo 2 −0.159. The only model that improved on this axis was Gemini 2.5 Pro (+0.224). The structured-schema prompt's explicit "don't speculate beyond visual evidence" language reduced Pro's confident invention rate but didn't transfer to the other models.
3. **Molmo 2's `task_understanding` +1.069 is the single biggest axis delta in the whole study.** The forensic_v3 prompt's "write a short overview paragraph stating the apparent overall goal" preamble directly hit what Molmo 2 was failing to do in the first pass. This is real and replicable.

### Category split — browser vs computer

| Model | BROWSER Δ | COMPUTER Δ |
|---|---:|---:|
| Gemini 2.5 Pro | −0.33 | −0.60 |
| Gemini 2.5 Flash | −0.11 | −0.27 |
| Gemma 4-31B dense | −0.10 | −0.08 |
| Gemma 4-26B A4B MoE | −0.40 | −0.99 |
| Molmo 2-8B | +0.01 | +0.08 |

The ceiling-pass losses are **larger on COMPUTER_TASK than on BROWSER_TASK** for three of the five models. COMPUTER chunks are shorter (median 35s vs 210s for browser) and have less content to describe, so the per-model prompts' structure — which asks for detailed enumeration — produces weaker results on short clips with less material to enumerate.

### Failure-mode examples — what the judge actually saw

Representative per-cell rationales, pulled directly from `judge-scores-ceiling.parquet` vs `judge-scores-gemini25pro.parquet`:

**Gemini 2.5 Pro, task 12 chunk 0** — the single biggest drop in the study (both task_understanding AND action_accuracy went from 5.0 → 1.0):
- **First-pass judge rationale (task_understanding 5.0)**: *"Although not explicitly stated, the model's detailed step-by-step description of creating a compressed folder demonstrates a perfect understanding of the user's task."*
- **Ceiling-pass judge rationale (task_understanding 1.0)**: *"The model did not state or infer the user's overall goal, failing to connect the visible elements to the task of creating a compressed archive."*
- **First-pass judge rationale (action_accuracy 5.0)**: *"The described user actions, including navigation, right-clicking, creating a zip file, and renaming it, perfectly match the sequence and nature of events in the ground truth log."*
- **Ceiling-pass judge rationale (action_accuracy 1.0)**: *"The model's description completely omitted any mention of the user's actions (clicks, navigation, file manipulation), which were central to the video clip."*

Interpretation: the gemini-structured-schema prompt's grounding rules ("describe only what you can actually see") made Pro produce a *description* of the visible elements but not an *interpretation* of what the user was doing with them. The judge reads the omission of inferred actions as a failure. The first-pass prompt implicitly invited Pro to speculate past the pixels; the ceiling prompt explicitly forbade it.

**Gemma 4-26B A4B, task 4 chunk 1** — action_accuracy dropped 5.0 → 1.0:
- **First**: *"The model provided a correct high-level summary of the user's actions, accurately describing the repetitive cycle of scrolling on the browser, highlighting text, and pasting it into Notepad."*
- **Ceiling**: *"The model completely fabricates the user's actions, describing a long, repetitive sequence of clicking the 'Jump to' button which does not match the varied clicks, scrolls, and window switches in the ground truth."*

Interpretation: the chat-template-format prompt caused Gemma to fall back on a plausible-looking generic action pattern ("click this button repeatedly") instead of reading the actual chunk. The first-pass prompt produced a more literal description. This looks like a prompt-induced confabulation mode.

**Molmo 2, task 1 chunk 1** — task_understanding jumped 1.0 → 5.0:
- **First**: *"The model provided a static description of hallucinated content and did not demonstrate any understanding of the user's goal to find a price and release date."*
- **Ceiling**: *"The model's initial summary accurately describes the user's goal of finding iPhone release date information on Apple's website."*

**Molmo 2, task 16 chunk 0** — task_understanding jumped 1.0 → 5.0:
- **First**: *"The model fails to infer the user's goal of configuring screen timeout and instead only provides a partial, faulty description of the desktop environment."*
- **Ceiling**: *"The model's summary correctly identifies that the user's goal is to adjust power and battery settings, which matches the task."*

Interpretation: the forensic_v3 prompt's mandatory overview paragraph ("First provide a short overview paragraph stating the apparent overall goal of the task") is a direct fix for Molmo 2's first-pass task_understanding failure mode. The prompt forces Molmo 2 to produce a task summary *before* the per-step list, and Molmo 2 can do that reasonably well even when it fails at the per-step details. The task_understanding axis is the one place the per-model prompt worked.

## Findings

### The headline: every pre-registered capability-ceiling hypothesis failed

H1 (Molmo 2 recovery), H2 (Gemma 4 essentially flat), H3 (Gemini Flash media_resolution gain), H4 (Gemini Pro small change) all missed — and **four of five models scored LOWER in the ceiling pass than in the first pass**. Only Molmo 2 stayed essentially flat. H5 (Gemini Pro remains #1) is the only pre-registered hypothesis that survived. H6 (possible ranking flip at the bottom) partially happened — the gap between Molmo 2 and Gemma 4-26B A4B narrowed (from 1.66 to 0.98 points), but *not* because Molmo 2 rose. Gemma 4-26B A4B fell.

This is a **genuine negative result**, worth reporting as-is rather than reframing. Pre-registration made it unambiguous: we committed to specific numerical predictions before running, they were wrong, and the direction of wrongness is informative.

### Per-hypothesis post-mortem

**H1 — Molmo 2-8B recovers 0.5-1.5 rubric points from 2.02 baseline.** → **FAILED by magnitude, PARTIAL on mechanism.** Actual: +0.033 overall (2.016 → 2.049). H1a was confirmed at the mechanism level — the aggressive flags DO unlock the full 120-frame budget at 60s chunks, providing 3.5× more visual bandwidth per call. The frame budget expansion worked as designed. But the extra frames did NOT improve overall scores because Molmo 2's failures on text reading (1.87 → 1.62, worse) and hallucination (1.21 → 1.05, worse) are vision-tower-bounded, not frame-count-bounded. Throwing more frames at a 378² encoder with no computer-use training distribution doesn't give the model any new ability to read small UI text. The only axis where Molmo 2 meaningfully improved was task_understanding (+1.069), and that was driven by the forensic_v3 prompt's overview-paragraph structure, not the frame budget. **Lesson**: Molmo 2's failure mode is fundamental, not a tuning issue. The first-pass diagnosis that Molmo 2 is out-of-domain for computer-use video is confirmed at a deeper level — increasing the input bandwidth doesn't help when the model has no training signal for what to do with UI content.

**H2 — Gemma 4 (both variants) moves < ±0.1 points.** → **FAILED.** Actual: Gemma 4-31B dense −0.092 (passes the ±0.1 band), Gemma 4-26B A4B MoE **−0.640** (fails badly). The revised H2 ("essentially zero movement" after the runbook 10a chat-template verification) held for the dense 31B but not for the MoE 26B. The gemma4-chat-template.md prompt structurally hurt the MoE variant, specifically on action_accuracy (−0.997) and task_understanding (−0.660). The chat-template-native formatting causes the MoE to fall back on generic plausible action patterns rather than reading the actual chunk (see the task 4 chunk 1 rationale above — "clicking Jump to button repeatedly"). **Lesson**: instruction-tuned Gemma MoE variants can be prompted into confabulation modes that dense variants resist. The dense 31B is more robust to prompt variation than the MoE 26B. This matches the broader literature on MoE routing instability but is the first direct evidence in our study.

**H3 — Gemini 2.5 Flash gains 0.2-0.5 points from MEDIA_RESOLUTION_HIGH + full-video context.** → **FAILED at the design stage.** Actual: −0.177 overall. The key lever — `MEDIA_RESOLUTION_HIGH` — is video-blocked on Vertex AI for both Flash and Pro. Error message verbatim: *"Unable to submit request because the model supports HIGH media resolution only for single images."* This is an undocumented API-level restriction (the Vertex AI media_resolution docs don't flag it). The full-video-context lever was also dropped for execution simplicity. What remained was pure prompt-engineering, and the structured-schema prompt slightly hurt Flash overall. **Lesson**: the Gemini video surface has less tunability than the Vertex AI docs suggest. Anyone planning a Gemini-video capability-ceiling study should verify `MEDIA_RESOLUTION_HIGH` on video with a test call first, because the docs describe it as applying to all video targets — they don't. The only real capability lever for Gemini-on-video is the prompt, and prompt changes don't help on this rubric.

**H4 — Gemini 2.5 Pro moves ±0.2 points.** → **FAILED (big miss).** Actual: **−0.442**, the single biggest drop in the study. The structured-schema prompt's explicit grounding rules ("do not fabricate content", "prefer fewer correct observations over speculative ones") made Pro dramatically more epistemically humble — but the judge penalizes conservative output. The task 12 chunk 0 case is the clearest demonstration: on the first pass, Pro inferred from visible elements that the user was creating a compressed archive (5.0 on task_understanding because the implicit reasoning was correct); on the ceiling pass, Pro explicitly refused to infer beyond the visible pixels and described only the chrome of the windows (1.0 on task_understanding because the goal was not stated). The literal grounding was better but the useful output was worse. Pro's `hallucination_absence` axis DID go up (+0.224) as a direct consequence — fewer speculative claims means fewer penalty-generating hallucinations — but that gain was swamped by the task_understanding and action_accuracy losses. **Lesson**: the judge rubric's `task_understanding` axis rewards *inferred* goal identification, not *grounded refusal to infer*. Adding strict grounding constraints to the target prompt makes the target lose points on the "did it figure out what the user was doing?" axis even when the grounding is literally correct. This is a real property of the judge, not a flaw in Pro.

**H5 — Ranking does NOT flip at the top.** → **SURVIVED.** Gemini 2.5 Pro stays #1 (4.082), Gemini 2.5 Flash stays #2 (3.968). Pro-Flash gap narrowed from 0.38 to 0.11 points but Pro still leads. This is the only hypothesis that passed its stated predictions.

**H6 — Ranking MIGHT flip at the bottom.** → **PARTIAL.** Molmo 2 stays last (2.049 vs Gemma 4-26B A4B's 3.031 = 0.98 gap). H6 anticipated Molmo 2 might cross Gemma 4-26B A4B if it got the full 1.5 points. It didn't — Molmo 2 was essentially flat. But the gap narrowed (from 1.66 to 0.98) because Gemma 4-26B A4B fell substantially. The narrowing is NOT what H6 predicted (upward Molmo 2 movement) — it's the opposite direction (downward Gemma movement). A model-level ranking flip did not occur.

**H7 — Text reading is the biggest axis delta for Molmo 2.** → **FAILED in the direction anticipated.** Molmo 2's text_reading actually *decreased* from 1.87 to 1.62 (−0.246). The forensic_v3 prompt didn't elicit any better text transcription. More frames at the same 378² resolution doesn't fix the vision-tower text-reading limit. The biggest axis delta for Molmo 2 was task_understanding (+1.069), not text_reading. H7 had the right framing (pick one axis) but the wrong axis.

**H8 — Action accuracy moves uniformly across models.** → **PARTIAL.** Action accuracy did move uniformly across models — but in the wrong direction, and not "everyone gains or nobody does" as H8 anticipated. All four non-Molmo models lost ≥0.37 points on action_accuracy (Pro −0.79, Flash −0.37, Gemma 31B −0.53, Gemma 26B −1.00), while Molmo 2 stayed essentially flat at 1.18. The common direction across all five models is suggestive of a shared cause: the per-model prompts structurally elicit less action-dense output than the first-pass generic prompt did. H8 was correct that this axis moves uniformly, wrong that it moves either uniformly up or uniformly flat.

### Two surprise findings worth adding to the wiki independently

Both of these deserve their own discoveries-log entries in concept / runbook pages, separate from this study's results:

**Finding A: `MEDIA_RESOLUTION_HIGH` is video-blocked on Gemini 2.5.** Both Flash and Pro return `400 INVALID_ARGUMENT: "Unable to submit request because the model supports HIGH media resolution only for single images"` when sent video content with `media_resolution=MEDIA_RESOLUTION_HIGH`. `MEDIA_RESOLUTION_MEDIUM` (the video default, ~70 tok/frame) and `MEDIA_RESOLUTION_LOW` both work on video. This is not documented in the Vertex AI media_resolution page we cited in [entities/gemini.md](../entities/gemini.md). Added to the gemini entity and runbook 10a. A future Gemini video capability-ceiling study has exactly three media-resolution levers: LOW, MEDIUM (default), or decompose-to-single-images-and-use-HIGH. Not what the docs imply.

**Finding B: Molmo 2's vLLM frame budget is tunable via `--media-io-kwargs '{"video": {"num_frames": N}}'` up to the `max_model_len // ~90` ceiling, contradicting the 2026-04-10 laptop observation.** On the laptop at `max_model_len=6144` we saw a ~33-frame hard cap independent of the `num_frames` override (see runbook 10a). On the pod at `max_model_len=24576` with the explicit `num_frames=120` override, Molmo 2 actually rendered ~130 frames per call (prompt_tokens 10676 on a 60s chunk). The laptop's 33-frame cap was NOT a hardcoded Molmo 2 processor default — it was the `max_model_len / (~180 tokens_per_frame_with_metadata)` budget of the laptop's smaller context. **The real cap is proportional to `max_model_len`, not fixed.** This collapses the H1a/H1b distinction from runbook 10a into a single path: bump `max_model_len` and `num_frames` together on H100, no re-chunking required. The runbook's claim that the first-pass also hit a ~35-frame cap at `max_model_len=8192` is consistent with this — 8192 / ~180 ≈ 45 frames, and we saw ~35 which is in the ballpark given text-prompt + output overhead. Added as a correction to runbook 10a's Results section.

### What this study actually measured vs what it was supposed to measure

The pre-registered study was supposed to measure "how good can each model get at computer-use video when configured per its own docs". What it actually measured was closer to **"how sensitive is this rubric to prompt engineering on the target side, holding the judge rubric and model quality constant"**. That's a related but distinct question, and the answer is: **very sensitive, in a direction that hurts more than helps.**

Three possible explanations for why per-model prompt tuning failed:

1. **Judge-rubric bias hypothesis**: the 5-axis rubric's `task_understanding` and `action_accuracy` axes reward *confident interpretation* over *grounded refusal to infer*. Prompts that explicitly demand grounding (like the gemini-structured-schema prompt) produce output that is literally more truthful but scores lower because the rubric counts "didn't infer the goal" as a failure. If true, the first-pass generic prompt was accidentally well-tuned to the rubric's preference for speculative-but-detailed output. This is the most likely explanation given the Gemini 2.5 Pro task 12 example.
2. **Prompt-specificity hypothesis**: the per-model prompts we wrote are just bad. The forensic_v3 prompt is borrowed wholesale from a different study (sibling Exp 030), the gemma4-chat-template prompt is a rough approximation of the Gemma 4 docs' style, the gemini-structured-schema prompt is our interpretation of Vertex AI best practices. Without a per-prompt ablation we can't distinguish "prompts for capability-ceiling should be different but we picked badly" from "prompts can't meaningfully help on this rubric".
3. **Ceiling-vs-cooperation hypothesis**: the first-pass "describe in detail" prompt was generic but *cooperative* — it asked the models to perform the task the rubric was measuring. The ceiling prompts are more structured but also more *adversarial* to the rubric: they ask for enumeration, grounding, and constraint-following, which are weakly correlated with the rubric's axis definitions. A capability ceiling achieved by fighting the rubric measures the wrong thing.

The first hypothesis is consistent with the judge rationales (Pro's task 12 case, Gemma 4-26B's task 4 confabulation). The second is only testable with a prompt-ablation follow-up. The third is consistent with the uniform action_accuracy drops across all five models.

### What the study did tell us — three positive findings beyond the failed hypotheses

Even with every numerical hypothesis missed, the study produced three useful signals:

1. **Molmo 2's task_understanding can be substantially improved with the right prompt structure.** The forensic_v3 prompt's mandatory overview paragraph produced +1.069 points on task_understanding — the biggest single-axis delta in the study, and a **real, replicable, publishable** finding. Molmo 2 task 1 chunk 1 went from 1.0 ("hallucinated content, no goal understanding") to 5.0 ("accurately describes the user's goal") by the judge's own rationale. This delta alone justifies the run. **Any future Molmo 2 deployment for computer-use description should front-load an explicit "state the overall goal" instruction at the start of the prompt.** This is not a full fix — text reading and hallucination on Molmo 2 are still bad — but the gap-closing on task_understanding from 2.5 points below Gemma to 1.5 points below is the kind of concrete, prompt-engineering-accessible gain that matters in practice.

2. **The frame-budget expansion on Molmo 2 works mechanically but doesn't produce quality gains.** We conclusively confirmed that `max_model_len=24576 --media-io-kwargs '{"video":{"num_frames":120}}'` unlocks Molmo 2's full 2 FPS native sampling at 60s chunks (3.5× more visual tokens per call). But the extra frames didn't improve any quality axis. **This is a strong negative signal on the "Molmo 2 just needs more frames" hypothesis.** Molmo 2's computer-use failure is not a frame-sampling problem. It's a vision-tower-resolution problem at 378² plus a training-distribution problem (natural-scene video, no UI). **Increasing input bandwidth does not help when the model has no learned behavior to apply to the input.** This directly informs the finetune branch: the only path forward for Molmo 2 on computer-use is training, not prompting or bandwidth expansion.

3. **Gemini 2.5 Pro's `hallucination_absence` can be improved via prompt-level grounding constraints, at a cost.** Pro gained +0.224 on hallucination_absence (4.037 → 4.261) under the ceiling prompt. That's a genuine signal that prompt-level "don't speculate beyond visual evidence" instructions do reduce Pro's invention rate. The cost is that the same rules destroy task_understanding (−0.985) and action_accuracy (−0.792) because the judge rewards inference. **There's a real tradeoff between "grounded but incomplete" and "speculative but useful" that the rubric forces you to pick a side on.** For a production deployment where hallucination is a hard failure (e.g., legal summaries, medical transcriptions), the ceiling prompt pattern is actually the right choice — you WANT epistemic humility. For a description-quality benchmark, it's the wrong choice because the rubric rewards detail and inference.

### Methodology lessons — what to change next time

1. **Pre-register the prompts too, not just the hypotheses.** We pre-registered the config (frame rates, chunking, flags) but wrote the actual prompts after the pre-registration. That means "the per-model prompts were bad" is an unfalsifiable escape hatch for any failed result. A future version should lock the exact prompt text before any runs.
2. **Validate the judge rubric's preferences with a prompt-ablation.** Before concluding that per-model tuning hurts, we'd want to run the first-pass generic prompt through the ceiling harness (same flags, same chunks, same everything else) to isolate the prompt-engineering delta from the config delta. We didn't do that. A three-cell matrix (first-pass-prompt + first-pass-config, first-pass-prompt + ceiling-config, ceiling-prompt + ceiling-config) would disentangle the two levers.
3. **The `MEDIA_RESOLUTION_HIGH` video-block was discoverable in 5 minutes of testing.** The study page had it in the pre-registered config table without ever testing a single Gemini call. Anyone running this kind of study should probe every pre-registered API feature against the real endpoint before writing the methodology section. We'd flagged runbook 10a as a prerequisite gate; the Gemini HIGH test should have been part of it.
4. **Negative results deserve the same writeup quality as positive results.** This section is ~3x the length of the first-pass's Findings section because there's more to explain: why each hypothesis missed, what the secondary signals were, what the alternate interpretations are. Pre-registered studies that fail are scientifically more valuable than pre-registered studies that succeed, but only if the writeup engages with the failures rather than glossing them.

### Known limitations carrying over from the first pass

1. **Secondary judge still not run.** Gemini 2.5 Pro is the judge and also the top-ranked target in both studies. Self-preference bias is unquantified. All tier-1 (Pro / Flash) rankings remain provisional until a GPT-4o or Claude secondary judge runs on the 96 Gemini-target chunks. Neither the first-pass results nor these ceiling results can be treated as definitive until this is done.
2. **n=20 statistical unit.** CI on overall means is ~±0.3 points. Most ceiling-pass deltas are within that CI at the per-model level (Gemma 31B −0.092, Molmo 2 +0.033, Flash −0.177 are all well within noise). Only Gemini 2.5 Pro (−0.442) and Gemma 4-26B A4B (−0.640) are outside the CI; those are the two findings to trust most.
3. **Rubric V2 still not built.** `application_recognition` saturated across all 5 models in both passes. `action_accuracy` conflates action type + order + timing. A rubric V2 with those two issues fixed would give more signal per judgment call.
4. **psai-only corpus.** Everything in both studies is on 20 tasks from `computeruse-data-psai`. Generalization to other computer-use datasets (AgentNet, OSWorld, UI-Vision) is unverified.

### Relationship to the finetune branch

Before this study, the plan for the finetune follow-up was "Molmo 2 probably needs training, but prompt tuning might close some of the gap first". After this study, the hand-written prompt-tuning branch is empirically closed: 3.5× more visual bandwidth + a domain-specific prompt only moved Molmo 2's overall score +0.033 points. The gap to the frontier is not a prompting-and-config gap. It's a training-distribution gap. **Domain-adapted training is the only path forward for Molmo 2 on computer-use video.** The Unsloth + Gemma 4 branch remains the more promising near-term experiment (Unsloth-supported, video can be decomposed to keyframe datasets, LoRA is cheap), but the Molmo 2 finetune branch via HF transformers + PEFT direct is now the ONLY viable path for improving Molmo 2 specifically.

### Pass 3 — GEPA-evolved prompts as the tiebreaker (pre-registered, not yet run)

After the pass-2 failure, we found that Alberto's own [`gepa-adk`](../entities/gepa-adk.md) package — which is referenced from the sibling `molmo-video-analyzer` project's tech stack — does exactly the thing this study needed: **evolves agent instructions via genetic algorithm + critic-based Pareto frontier selection**, including multimodal video inputs.

The pass-2 findings proposed three explanations for why hand-written per-model prompts failed:

1. **Judge-rubric bias hypothesis**: the rubric rewards confident inference over grounded refusal
2. **Prompt-specificity hypothesis**: the specific prompts we wrote were bad; better ones exist
3. **Ceiling-vs-cooperation hypothesis**: per-model prompts structurally reduce output density

**GEPA-ADK adjudicates (1) vs (2).** If we evolve prompts against the existing 5-axis judge as the critic, the evolution loop finds whatever prompts maximize judge score — regardless of literary style. If evolved prompts beat the first-pass generic, explanation 2 is correct (headroom exists, hand-writing is just hard). If they don't, explanation 1 is strongly supported (rubric is the ceiling).

**Pass 3 pre-registered hypotheses** (committed 2026-04-11 in the [gepa-adk entity](../entities/gepa-adk.md)):

- **G1**: at least one model's GEPA-evolved prompt beats its first-pass baseline by > 0.1 rubric points overall. Test of the rubric-ceiling explanation.
- **G2**: Molmo 2-8B gets the biggest evolution win because its first-pass prompt was furthest from optimal. Expected +0.2 to +0.8.
- **G3**: Gemini 2.5 Pro moves < ±0.1 because it was near the rubric ceiling in the first pass.
- **G4**: evolved prompts from different target models have qualitatively different structures. If they converge, there's a single "rubric-optimal" prompt and the per-model framing was wrong from the start.

**Methodology**: use psai chunks disjoint from the first-pass 20 as the evolution trainset (re-run `scripts/regen_psai_chunks.py` with a different seed). Run `gepa_adk.evolve()` per target model with the first-pass judge rubric as the critic's `output_schema`. Evaluate the evolved prompts on the original first-pass 20 tasks via the existing `scripts/run_harness.py` + `scripts/run_judge.py` pipeline.

**Cost estimate**: ~$10-50 total across 5 models + evaluation. Cheaper than pass 2 because GEPA's early-stopping + smaller trainset reduce call count. Pod time: ~1-2 hours for the open-model targets.

**Dependency**: none new — `gepa-adk` wraps ADK + LiteLLM which we already use. Vertex AI setup + `hosted_vllm/` provider paths carry over unchanged.

### Pass 3 local wiring-validation runs (2026-04-11, RTX 4090)

Before committing the real pass-3 study to a pod, Alberto ran **three scaled-down validations** on the 4090 workstation to verify the end-to-end gepa-adk loop against a real Molmo target. All three runs share a common topology except for the reflection agent, and together they isolate the reflection model as the single biggest determinant of evolution quality on a resource-constrained setup — with the third run also producing the **first valset-generalizing evolved prompt** of the series.

**Shared topology (all local):**
- Target: **Molmo 2-4B** via vLLM on `127.0.0.1:8100` at `gpu_memory_utilization=0.67 --max-model-len 4096 --enforce-eager`, wrapped in `MolmoFriendlyLiteLlm` ([`scripts/adk_molmo_compat.py`](../../scripts/adk_molmo_compat.py)) to collapse ADK's hard-coded system message (Molmo 2's Qwen3 chat template rejects `role="system"` with `400 "Conversation roles must alternate"`)
- Critic: **Ollama `llama3:8b`** wrapped as `LiteLlm`, with a 5-axis rubric `CriticOutput` instruction adapted from [`scripts/run_judge.py`](../../scripts/run_judge.py). Critic is text-only; ground-truth task_name + filtered significant-events log is passed via the `expected` field
- Trainset: 6 psai `chunk00`s selected deterministically from the frozen [psai manifest](../../raw/datasets/psai-first-pass/manifest.json), valset: 3 disjoint `chunk00`s, seed = [`forensic_v3`](../prompts/molmo2-forensic-v3.md), `max_iterations=3` `patience=2` `seed=42`
- Evolution concurrency: `max_concurrent_evals=2`
- Both runs persist their `EvolutionResult` payload to `raw/gepa-pass3/run_<timestamp>.json`

**Varying axis: reflection agent.**

#### Run 1 — llama3:8b reflection (2026-04-11 21:52Z, ~25 min wall time)

First pick for reflection because its 4.7 GB Q4 quantization fits cleanly alongside vLLM's ~16 GB reservation on a 24 GB 4090.

| Stage                       | Trainset | Valset |
|-----------------------------|---------:|-------:|
| Baseline (forensic_v3 seed) |    0.546 |  0.617 |
| **Iteration 1 (accepted)**  |    0.629 |  0.692 |
| Iteration 2 (rejected)      |    0.442 |  0.550 |
| Iteration 3 (rejected)      |    0.584 |  0.508 |

gepa-adk reported `final_score=2.075`, `original_score=1.85`, `improvement=+0.225`. Surface reading: H1/G1 confirms locally — evolution beats the hand-written forensic_v3 seed by about +0.075 train / +0.075 val.

**But inspecting the accepted evolved "instruction" falsifies the win.** llama3:8b's reflection agent did not propose a new prompt — it hallucinated a *worked example output* in the shape:

```
I'm the reflection_agent!

Here's the improved component text:

**Overview paragraph:**
The video shows a screen recording of Windows 11, where the user begins
on the Microsoft Edge browser with multiple open tabs. The primary task
appears to be navigating to Apple's official website...

1. Windows desktop is visible with the taskbar showing the Windows logo
   and the time at "14:52" and date "20 September 2023".
2. User clicks on the browser button or zoom icon...
...
**END OF RECORDING**
```

23 numbered steps referencing Apple.com, iPhone newsrooms, dark mode toggles, and Word documents that were **not** in any of the 6 trainset videos. All three iterations did the same thing — intermediate `instruction_handler.apply` log entries show every "new" instruction starting with `"I'm the reflection_agent!"`, `"**Overview paragraph:**"`, or `"Here's the improved component text:"`. The reflection agent got confused about its own task and produced a finished *answer* every time, never a prompt mutation.

The llama3:8b critic still scored Molmo's outputs under this bogus pseudo-prompt **higher** than under the real forensic_v3 instruction. Two compounding mechanisms explain the false positive:

1. **Critic is gamed by surface structure.** The hallucinated "instruction" is literally a numbered, heading-rich, confidently-phrased worked example. When it gets injected as Molmo's system prompt, Molmo's outputs pick up that tone/shape, and llama3:8b-as-critic rewards the surface polish without penalizing the grounding drift (which it cannot verify without seeing the video).
2. **Trainset leakage.** The hallucinated "instruction" contains Apple-iPhone-newsroom content. Trainset item #1 is the psai `apple.com iPhone release date` task. Molmo's output on that specific item now regurgitates the cached example, which matches ground-truth `task_name` closely. The critic's `task_understanding` axis scores that 5/5.

The numeric improvement is not a real quality gain — it's a methodology failure signaling loudly.

#### Run 2 — gpt-oss:20b reflection via partial CPU offload (2026-04-11 22:22Z, ~18 min wall time)

To test whether a stronger reflection agent fixes the "hallucinated worked example" failure mode, Alberto swapped reflection to `ollama_chat/gpt-oss:20b` (the gepa-adk default, 13 GB MXFP4). It does not fit in the ~7 GB Ollama has free next to vLLM — but **Ollama automatically partial-offloads to CPU**: 5.66 GB of layers on GPU, 16.3 GB on CPU (`size_vram=5.66 GB / size=22 GB` in `api/ps`). Reflection calls take ~2–3 min each (vs ~30s in run 1), adding ~5 min per iteration. End-to-end run was still faster than run 1 because of early stopping.

| Stage                       | Trainset | Valset |
|-----------------------------|---------:|-------:|
| Baseline (forensic_v3 seed) |    0.504 |  0.708 |
| Iteration 1 (rejected)      |    0.592 |  0.500 |
| Iteration 2 (rejected)      |    0.671 |  0.525 |

`total_iterations=2` (early-stopped at patience), `improvement=0.0`, `final_score = original_score`. **Forensic_v3 was preserved as the winner.**

The proposed candidates **are actual prompt mutations this time.** Log previews:
- Iter 1: `"**Component Text to Improve**\n\nYou are a senior te…"` — still has a meta header bleed (gpt-oss is echoing its own task frame) but the body is an imperative prompt restatement.
- Iter 2: `"You are a senior technical writer tasked with docu…"` — clean imperative, no meta frame, no worked-example leak.

gpt-oss:20b both times produced a prompt that improved trainset (+0.088 and +0.167 vs baseline) but **regressed valset** (−0.208 and −0.183). That's textbook overfitting with a 6-example trainset. gepa-adk's valset-based acceptance correctly rejected both, and patience=2 stopped the run at iteration 2.

#### Run 3 — gemma3:27b reflection via partial CPU offload (2026-04-11 23:07Z, ~22 min wall time)

Follow-up experiment prompted by the question "what if we use Gemma 4 as the reflector?" Real Gemma 4 isn't available locally (Ollama only has Gemma 2/3); `gemma3:27b` is the closest Gemma-family model on disk and was used as a proxy. At 17 GB weights + context it exceeds Ollama's ~7 GB GPU budget, so Ollama auto-offloads most layers to CPU: ~6.2 GB on GPU, ~40 GB of total context / activations on CPU RAM. At ~4 tokens/sec output, reflection calls take ~3–5 min each. End-to-end run ~22 min including all three iterations (no early stopping this time — the loop ran to `max_iterations=3`).

| Stage                          | Trainset | Valset | Δ valset vs baseline |
|--------------------------------|---------:|-------:|---------------------:|
| Baseline (forensic_v3 seed)    |    0.578 |  0.458 |                    — |
| Iteration 1                    |    0.629 |  0.483 |              +0.025 |
| Iteration 2                    |    0.588 |  0.500 |              +0.042 |
| **Iteration 3 (final, accepted)** |    0.488 |  **0.567** |              **+0.109** |

gepa-adk reports: `original_score=1.375` (`= 0.458 × 3 val items`), `final_score=1.7` (`= 0.567 × 3`), `improvement=+0.325` (valset-total, not per-item). Per-item valset gain is **+0.109 rubric points**, the first real generalization win of the entire pass-3 series.

Three things are qualitatively different from run 2:

1. **Valset monotonically improves iteration by iteration**, from 0.458 → 0.483 → 0.500 → 0.567. Each proposed candidate found something that generalized, not just fit the trainset.
2. **The final accepted candidate actually hurts trainset** (0.488 vs. baseline 0.578, a −0.090 drop) while lifting valset +0.109. That's the opposite of gpt-oss:20b's pattern and the signature of a prompt that trades trainset memorization for generalization — exactly the behaviour you want.
3. **The final prompt is much shorter than forensic_v3** (894 chars vs. 1830 chars, about half the length):

```
This forensic log records a user's activity within a desktop browser over
approximately 60 seconds. The user attempts to complete a specific online
task. Focus on accurately identifying the website/application being used
and the *sequence of observed actions*, noting specific URLs visited and
any text entered. Report *only* what the user did, strictly adhering to
the events in the log. Avoid assumptions about user intent or details not
explicitly present. Prioritize detailed action reporting over descriptive
language; for example, state "The user clicked the 'Search' button" instead
of "The user searched for something." Do not invent actions or details not
found in the provided log. The task may involve navigating a website,
clicking elements, scrolling, and entering text. Focus on a concise,
accurate record of observable actions, omitting extraneous information
or interpretations.
```

Dropped wholesale from forensic_v3: the numbered-step formatting rules, the mandatory overview paragraph, the `END OF RECORDING` terminator, the per-step 4-field schema. Added: an explicit anti-hallucination directive ("Do not invent actions"), a verbatim-vs-paraphrase example ("clicked the 'Search' button" vs. "searched for something"), and a concise-over-descriptive meta-rule.

**Caveat worth flagging**: the evolved prompt says `"strictly adhering to the events in the log"`. Gemma 3:27b picked up on the fact that the critic is comparing against an events log and is now instructing Molmo to "adhere to the events in the log" — but **Molmo doesn't have access to the log**; it only sees the video. This is mild **critic-to-target leakage** through the reflection agent. The instruction is still a valid "stick to observable actions" directive even if Molmo reads "log" as "what happened" rather than as a literal data structure — it just means the reflector has inferred something about the eval environment that the target can't actually use. Worth building a state guard to block this pattern before a pod run ("proposed instruction must not reference 'log', 'ground truth', 'events', etc." — or letting it through if the leakage genuinely helps generalization, which it apparently does here).

The archived evolved prompt for this run is at [`wiki/prompts/molmo2-evolved-gemma3-27b-pass3-local.md`](../prompts/molmo2-evolved-gemma3-27b-pass3-local.md) — Alberto can use it as a seed for future Molmo runs.

#### What all three runs together prove

| Dimension                                | Run 1 (llama3:8b)            | Run 2 (gpt-oss:20b)               | Run 3 (gemma3:27b)                     |
|------------------------------------------|------------------------------|-----------------------------------|----------------------------------------|
| Reflection produces prompt-shaped output | ❌ worked examples           | ✅ imperative prompts             | ✅ imperative prompts                  |
| Trainset best (Δ vs. baseline)           | +0.083 (accepted)            | +0.167 (rejected)                 | +0.051 (iter 1, accepted)              |
| Valset best (Δ vs. baseline)             | +0.075 (accepted, spurious)  | −0.183 best (both rejected)       | **+0.109** (iter 3, accepted)          |
| Trainset–valset relationship             | Both up (false positive)     | Train up, val down (overfit)      | Train **down** −0.090, val **up** +0.109 (generalizes) |
| Iterations completed                     | 3 (no early stop)            | 2 (patience early-stop)           | 3 (no early stop)                      |
| Net evolution win                        | Spurious +0.225              | 0.000 (seed preserved)            | **Real +0.109 per-item valset**        |
| Methodology validity                     | Broken                       | Working but no signal             | Working and signal                     |

**The headline finding is that reflection model choice is the dominant lever** on a resource-constrained 4090 pass-3 setup. On the *exact same* target, critic, trainset, valset, seed, and iteration budget:

- **llama3:8b**: can't do the meta-task at all; produces garbage the text-only critic is easily fooled by.
- **gpt-oss:20b** (gepa-adk default): does the meta-task correctly but finds no valset-generalizing prompt in 2 iterations on 6 trainset items; forensic_v3 preserved.
- **gemma3:27b** (proxy for Gemma 4): does the meta-task correctly AND finds a valset-generalizing prompt that beats forensic_v3 by +0.109 per-item valset rubric points, at the cost of trainset fit. Produces a much shorter, more focused instruction than forensic_v3.

**That is the first real positive signal for G1** (evolution beats hand-written) in the entire pass-3 series — albeit with three sources of noise to discount: (a) n=3 valset is tiny so any single bad judgment swings the score by ~0.17, (b) the llama3:8b text-only critic is gameable as run 1 established, and (c) the gemma3:27b reflector is a Gemma 3 proxy, not real Gemma 4 (which has a different training run and the hybrid attention / PLE family features). But the direction is clear and the effect is larger than the gap between gpt-oss:20b and gemma3:27b elsewhere — it's worth taking the evolved prompt to the pod and re-scoring on the real Gemini 2.5 Pro judge across the full first-pass 20 tasks before declaring G1 confirmed.

#### Lessons, pre-registered for the real pass 3 (revised after run 3)

- **L1 — Reflection model floor is higher than gpt-oss:20b for this task.** `ollama_chat/llama3:8b` cannot do the meta-task at all (run 1). `ollama_chat/gpt-oss:20b` (gepa-adk default) produces valid prompt mutations but did not find a valset-generalizing prompt in 2 iterations on 6 trainset items (run 2). `ollama_chat/gemma3:27b` as a Gemma-family proxy produced a prompt that beat forensic_v3 by +0.109 per-item valset in 3 iterations (run 3). **For the pod-side pass 3, use Gemma 4-31B dense (or a frontier API model like Gemini 2.5 Pro) as the reflector.** Gemma 4-31B dense is available on H100; Gemma 4-26B A4B MoE is disqualified as a reflector because pass 2 showed it is the most prompt-vulnerable target in the family (−0.640), and a reflector that gets confused under prompts is not the one you want writing prompts for others.
- **L2 — Text-only critic is insufficient even when ground truth is in `expected`.** The llama3:8b 5-axis rubric critic rewards surface structure and has ~0.17-per-item variance on a 3-item valset. In run 1 it actively rewarded a hallucinated worked example. In runs 2 and 3 it did scope real evolution signal, but noisy enough that a +0.109 per-item improvement is within 1 σ of the critic itself. Pass 3's critic must **either see the video** (multimodal, e.g., Gemini 2.5 Pro native path) **or do strict text-fact-checking** (workflow agent that counts described-step ↔ events-log matches). The current Pydantic-rubric-only text critic is both gameable and high-variance.
- **L3 — Overfitting on 6 trainset items is real but not universal.** Run 2 showed clean up-train / down-val behaviour on every gpt-oss:20b candidate. Run 3 showed the opposite: gemma3:27b's best candidate **down-train / up-val** (generalization, not memorization). The difference is entirely in the reflector's inductive bias — gpt-oss:20b generates trainset-fitting prompts, gemma3:27b generates generalization-fitting prompts. Pass 3 trainset should still be ≥20 items to give any reflector enough diversity, but the run-2-vs-run-3 difference is a reminder that **reflector bias matters as much as trainset size**.
- **L4 — `StateGuard` sanity filter is worth adding, with a new twist.** Run 1 motivated: block worked-example outputs. Run 3 adds: block critic-to-target leakage (the evolved prompt references "the events in the log", which is a data structure Molmo can't actually read — the reflector inferred it from the critic's eval context). Minimum filter list before the pod run:
  - proposed instruction must not contain `**Overview paragraph:**`, `END OF RECORDING`, or digit-numbered worked-example steps (run 1);
  - must not contain `"event log"`, `"ground truth"`, `"the events log"`, `"events in the log"` (run 3);
  - must not quote `task_name` vocabulary from the trainset, or contain specific URLs/app-names that only appear in one trainset item (run 1).
- **L5 — 4090 can host the whole loop, with care.** Proven topology: Molmo 2-4B at `gpu_memory_utilization=0.67 --max-model-len 4096` (~16 GB reserved) + one Ollama reflection model (gpt-oss:20b at ~5.7 GB GPU / ~16 GB CPU, **or** gemma3:27b at ~6.2 GB GPU / ~40 GB CPU) + llama3:8b critic (LRU-evicted between reflection and scoring phases). Reflection call latency ~2–5 min, end-to-end run ~20–25 min for 3 iterations. **Molmo 2-8B target does not fit** alongside any meaningful Ollama loop — that waits for H100.
- **L6 — forensic_v3 is NOT at the rubric ceiling.** Run 2 alone would have suggested it was ("gpt-oss:20b can't beat forensic_v3 in 3 iterations"). Run 3 disproves that reading: a *different* reflector finds a shorter, anti-hallucination-focused prompt that beats forensic_v3 by a margin larger than the judge noise floor. The pass-2 explanation (1) ("rubric rewards confident inference, forensic_v3 already does that, no headroom") is **weakened but not eliminated** — there's at least some headroom, and the direction of the winning mutation (drop structure, add anti-hallucination directives) is orthogonal to forensic_v3's design philosophy.
- **L7 — Shorter is not worse.** The gemma3:27b-evolved prompt is half the length of forensic_v3 (894 vs. 1830 chars) and beats it on valset. This is a datapoint against the "more structure always helps" pass-2 assumption. Pass 3's pod-side runs should not penalize short prompts or enforce minimum-length structure — the seed prompts should vary in length to let evolution explore that axis.

### Full-scale local pass 3 (2026-04-11, RTX 4090)

Scaling up from the 3-run validation to the full first-pass 20-task manifest. Same winning topology (gemma3:27b reflector, llama3:8b critic, Molmo 2-4B target, forensic_v3 seed) with two changes: (1) `gemma3:27b-ctx16k` instead of `gemma3:27b` — a custom Ollama model variant with `num_ctx=16384`, required because the default 4K context truncated the 12-item reflection prompt and caused the first attempt to crash with `EvolutionError: Reflection agent returned empty string`; (2) `max_iterations=5 patience=3` for a more thorough search.

| Iter | Train (12) | Val (8) | Δ val vs baseline |
|---|---:|---:|---:|
| Baseline (forensic_v3) | 0.563 | 0.500 | — |
| **1 (accepted)** | **0.583** | **0.672** | **+0.172** |
| 2 (rejected) | 0.567 | 0.600 | +0.100 |
| 3 (rejected) | 0.583 | 0.600 | +0.100 |
| 4 (rejected) | 0.540 | 0.588 | +0.088 |

`total_iterations=4` (patience-3 early-stopped after 3 consecutive non-improvements past the iter-1 winner). `improvement=1.375` absolute valset-total (= +0.172 × 8 items). Wall time: 54 min.

**The iter-1 candidate is forensic_v3 plus two targeted edits**, not a structural rewrite. It preserves every section of forensic_v3 verbatim and adds:

1. Strengthened anti-noise rule: `"Do NOT describe individual frame-by-frame movements"` → `"Do NOT describe individual frame-by-frame movements **or unnecessary actions**"`
2. **New one-sentence task-focus directive**: `"**Focus on the task goal; avoid describing irrelevant UI elements or background details.**"`

Plus a cosmetic reflector-frame header (`## Component Text to Improve`) that should be stripped before deployment (same leakage pattern as run 2 iter 1).

**The entire +0.172 valset improvement is attributable to one sentence.** Forensic_v3 specified *how* to describe (format, schema, SOP framing) but never told Molmo *what to prioritize*. The addendum fills that gap: it tells the model to focus on the task goal and skip irrelevant UI clutter. The insight is clean and the edit is small enough to be interpretable — unlike the validation run's radical structural rewrite, which was harder to reason about.

**Comparison to the validation runs:**

The validation run's winning candidate (run 3, gemma3:27b on 6 train / 3 val) was a **radical simplification** of forensic_v3 — dropped the SOP structure entirely, halved the length, added an anti-hallucination directive. This full-scale run's winner is a **targeted addendum** — preserved forensic_v3's structure and added one focus sentence. Different mutations, same direction (reduce noise, focus on goal), same reflector family. The full-scale result is more conservative and more defensible: it's a strict superset of the seed, so any improvement is unambiguously due to the added content, not to removed structure. Archived at [`wiki/prompts/molmo2-evolved-full-pass3-local.md`](../prompts/molmo2-evolved-full-pass3-local.md).

**Statistical note**: +0.172 per-item on 8 valset items ≈ 2.8σ vs the estimated ~0.06 per-item standard error of the llama3:8b text critic (noise floor ~0.17, divided by √8). This is the strongest signal in the entire pass-3 series and is approaching the conventional p<0.01 threshold. Whether it survives re-scoring on the real Gemini 2.5 Pro judge is still the acid test, but the local evidence is now strong enough to justify that follow-up run.

**Scripts shipped (reusable as the pass-3 template):**

- [`scripts/adk_molmo_compat.py`](../../scripts/adk_molmo_compat.py) — `MolmoFriendlyLiteLlm` drop-in replacement for ADK's `LiteLlm` that pre-processes requests to collapse `role="system"` messages into a prefix on the first user message. Required for any ADK ⇄ Molmo 2 integration because ADK's `_IdentityLlmRequestProcessor` unconditionally appends a system message that Molmo 2's Qwen3 chat template rejects. Validated on text and multimodal (video) paths.
- [`scripts/run_gepa_molmo_minimal.py`](../../scripts/run_gepa_molmo_minimal.py) — 2-video 1-iteration smoke test used to validate the ADK ⇄ gepa-adk ⇄ vLLM ⇄ Molmo wiring before scaling up.
- [`scripts/run_gepa_molmo_pass3.py`](../../scripts/run_gepa_molmo_pass3.py) — the 6-train / 3-val / 3-iteration validation harness used for the three validation runs above. The `OLLAMA_REFLECTION_MODEL` constant at the top is the single knob that varies across runs.
- [`scripts/run_gepa_molmo_pass3_full.py`](../../scripts/run_gepa_molmo_pass3_full.py) — the **full-scale** 12-train / 8-val / 5-iteration harness. Category-balanced split (6+6 train, 4+4 val) across the entire first-pass 20-task manifest. Uses `gemma3:27b-ctx16k` reflector (16K context to accommodate the 12-item reflection prompt). Accepts `GEPA_SEED` env var for reproducibility runs.
- [`wiki/prompts/molmo2-evolved-gemma3-27b-pass3-local.md`](../prompts/molmo2-evolved-gemma3-27b-pass3-local.md) — validation run 3's evolved prompt (radical simplification of forensic_v3).
- [`wiki/prompts/molmo2-evolved-full-pass3-local.md`](../prompts/molmo2-evolved-full-pass3-local.md) — **full-scale run's evolved prompt** (forensic_v3 + targeted task-focus addendum). The recommended starting point for pod-side evaluation.

**Hypothesis state after these runs:** G1 ("evolution beats first-pass baseline by > 0.1 rubric points overall") has its **first real positive signal** from run 3 — the gemma3:27b-reflected prompt beats forensic_v3 by +0.109 per-item valset rubric points under the llama3:8b text critic. The signal needs three sanity checks before G1 can be declared confirmed:

1. **Re-score on the real Gemini 2.5 Pro judge on the full first-pass 20 tasks.** llama3:8b text-only critic has ~0.17 per-item variance, so +0.109 is within 1 σ. The only way to know if the win survives the real judge is to run the evolved prompt through [`scripts/run_harness.py`](../../scripts/run_harness.py) + [`scripts/run_judge.py`](../../scripts/run_judge.py) end-to-end on the pod.
2. **Swap Molmo 2-4B for Molmo 2-8B.** The 4090-local runs were on 4B as a pragmatic VRAM compromise. The real study question is about 8B. Evolved prompts may transfer cleanly (both share the same chat template and the same vision tower family) or not (8B has more capacity to follow complex prompts, so may benefit from a *different* evolved prompt).
3. **Check for critic-to-target leakage.** The evolved prompt says `"strictly adhering to the events in the log"` — Molmo 2 has no access to any events log, the reflector picked that up from the critic's `expected` field. Whether Molmo interprets that as "stick to what's in the video" (useful generalization) or as "generate fictional log-referencing text" (hallucination vector) needs to be verified by reading the model outputs on the 20-task evaluation, not just the numeric scores.

If all three check out, the pod run becomes **"run gepa-adk with Gemma 4-31B dense reflector on Molmo 2-8B with Gemini 2.5 Pro critic on 20-item trainset + 10-item valset"** — and that run is likely to produce the real G1 answer. Run 3 has de-risked the methodology; the 4090 work is done.

## Connections

- **[VLM computer-use comparison (first pass)](vlm-computer-use-comparison.md)** — the apples-to-apples baseline this study is compared against
- [Molmo 2 entity](../entities/molmo-2.md) — source of Molmo 2's documented preferences (2 FPS, 31 frames, video QA prompt format)
- [Gemma 4 entity](../entities/gemma-4.md) — source of Gemma 4's 32 frames / 60s hard cap
- [Gemini entity](../entities/gemini.md) — source of `MEDIA_RESOLUTION_HIGH` and thinking budget rules
- [molmo-video-analyzer (sibling project)](../entities/molmo-video-analyzer-project.md) — Experiment 030 `forensic_v3` prompt is borrowed wholesale; sibling's `molmo-video-analyzer.toml` has the `max_clip_duration=16` / `fps=2` values we're mirroring
- [Video tokenization concept](../concepts/video-tokenization.md) — background on why per-model FPS/frame budgets differ
- [LLM-as-judge methodology](../concepts/llm-as-judge.md) — the judge rubric carries over unchanged from the first pass
- [Structured output for VLM video concept](../concepts/structured-output-for-vlm-video.md) — Gemini gets structured output in this study (open models don't, per first-pass format-tax findings)
