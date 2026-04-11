---
title: "VLM computer-use capability ceiling study"
type: study
status: scaffold
tags: [study, molmo2, gemma-4, gemini, computer-use, vlm, per-model-config, capability-ceiling]
created: 2026-04-10
updated: 2026-04-10
prerequisites_verified: 2026-04-10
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

**Status**: **Scaffold.** Not yet run. Pre-registered hypotheses + per-model config plan below.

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
6. **Run the per-model harness**. Needs a new harness script (`scripts/run_harness_capability_ceiling.py`) that reads the per-model manifest + per-model prompts + per-model config and iterates each model's chunks with its own settings. Not just a parameter change to `run_harness.py` — this is a new harness.
7. **Run the judge** on the new 306-row output set. Can reuse `scripts/run_judge.py` unchanged — the judge is agnostic to chunk count and just scores whatever comes in.
8. **Aggregate chunk scores to task level** — reuse the Step 2 aggregation block from runbook 07.
9. **Compare to first-pass task-level scores** in a side-by-side table, per model.
10. **Write Findings** — test each H1-H8 hypothesis against actual results, document deviations.

**Estimated total wall time**: ~4-5 hours on the pod (slightly more than the first pass because of the per-model setup overhead and the 3.5× Molmo 2 chunk count).

**Estimated total cost**: ~$15-20 total.

## New runbooks needed before this study can run

None of these exist yet:

- [ ] `wiki/runbooks/10-per-model-chunking.md` — how to re-chunk the psai manifest into per-model clip-length variants
- [ ] `wiki/runbooks/11-per-model-harness.md` — the capability-ceiling harness execution path, referencing `scripts/run_harness_capability_ceiling.py` (to be written)
- [ ] `wiki/prompts/molmo2-forensic-v3.md` — Molmo 2 prompt template
- [ ] `wiki/prompts/gemma4-chat-template.md` — Gemma 4 prompt + chat_template formatting rationale
- [ ] `wiki/prompts/gemini-structured-schema.md` — Gemini prompt + Pydantic schema

## Results

_Pending — not yet run._

## Findings

_Pending — filled in after the first execution of this study._

## Connections

- **[VLM computer-use comparison (first pass)](vlm-computer-use-comparison.md)** — the apples-to-apples baseline this study is compared against
- [Molmo 2 entity](../entities/molmo-2.md) — source of Molmo 2's documented preferences (2 FPS, 31 frames, video QA prompt format)
- [Gemma 4 entity](../entities/gemma-4.md) — source of Gemma 4's 32 frames / 60s hard cap
- [Gemini entity](../entities/gemini.md) — source of `MEDIA_RESOLUTION_HIGH` and thinking budget rules
- [molmo-video-analyzer (sibling project)](../entities/molmo-video-analyzer-project.md) — Experiment 030 `forensic_v3` prompt is borrowed wholesale; sibling's `molmo-video-analyzer.toml` has the `max_clip_duration=16` / `fps=2` values we're mirroring
- [Video tokenization concept](../concepts/video-tokenization.md) — background on why per-model FPS/frame budgets differ
- [LLM-as-judge methodology](../concepts/llm-as-judge.md) — the judge rubric carries over unchanged from the first pass
- [Structured output for VLM video concept](../concepts/structured-output-for-vlm-video.md) — Gemini gets structured output in this study (open models don't, per first-pass format-tax findings)
