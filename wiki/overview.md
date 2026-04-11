# Overview

## Study goal

Empirically compare **Molmo 2**, **Gemma 4**, and a **recent Gemini** model on **computer-use video understanding** using open-source datasets. Produce a defensible per-model statement about:

- **Quality**: how well does it describe what the user is doing?
- **Limitations**: where does each model fail? Frame count? Scene complexity? UI element recognition? Temporal grounding?
- **Cost / latency**: realistic per-clip cost at a given quality level
- **Practical serving shape**: HF transformers vs vLLM vs API, hardware requirements, throughput

## Why this matters

Computer-use agents need to *understand* what they see. Screen recordings are the cheapest training/eval signal available, and multiple public datasets now ship with verified ground truth. The question is **which open VLM is actually useful for this today**, and **how close is the gap to the closed frontier**.

Molmo 2 and Gemma 4 are the two strongest open options with native video input. Gemini 2.5 Flash / Pro / 3.0 are the frontier closed baselines. This study measures the gap on a domain (computer-use video) that hasn't been benchmarked as extensively as natural video.

## Status

**2026-04-10 evening — First pass complete.** 20 psai tasks → 48 60-second chunks → 240 inference calls → 240 judge scores. Zero inference errors, 239/240 fully-scored judgments. → **[Full results and findings in the study page](studies/vlm-computer-use-comparison.md#results-first-pass--2026-04-10)**

**Headline result**: Gemini 2.5 Pro 4.52 > Gemini 2.5 Flash 4.15 > Gemma 4-31B 3.82 > Gemma 4-26B A4B 3.67 > **Molmo 2-8B 2.02** (task-level overall out of 5). Molmo 2 fails catastrophically on computer-use video — 2.5 rubric points below the frontier — empirically disconfirming the paper's "beat Gemini 3 Pro on video tracking" claim for UI content, exactly as caveat 2 predicted.

Completed:
- [x] Molmo 2 model card ingest
- [x] Gemma 4 all-variants model card ingest
- [x] Gemini video API surface (Vertex AI path chosen)
- [x] HF transformers vs vLLM for video concept
- [x] vLLM video / multimodal serving primitives (ground-truthed against sibling `../molmo-video-analyzer`)
- [x] Computer-use dataset landscape (6 candidates → psai chosen)
- [x] Video tokenization concept
- [x] LLM-as-judge + evaluation benchmarks concepts (ARGUS + VideoGUI + GUI-World lit review)
- [x] Study methodology page
- [x] Runbooks 01-07 scaffolded; 02/03/04 linted through first execution with discoveries logged; 05 descoped; 06/07 pending post-execution lint (planned)
- [x] First pass: **240 calls, 5 models, n=20 tasks, 48 chunks**, zero errors

Pending:
- [ ] **Secondary judge on Gemini target rows (REQUIRED FOR ANY TIER-1 CLAIM)** — quantify Gemini 2.5 Pro self-preference on the 96 Gemini target chunks from the first pass + another 96 from the ceiling pass via GPT-4o or Claude Sonnet 4.5. **Until this runs, ALL Gemini 2.5 Pro / Flash rankings in BOTH studies remain provisional.** Gemma and Molmo rankings are not affected. Cheapest open task on the board — ~$3 API cost, no pod needed, ~30 min to write the adapter and kick off.
- [x] **[Capability ceiling study (pass 2)](studies/vlm-computer-use-capability-ceiling.md)** — **executed 2026-04-11, H1-H4 all failed.** 4 of 5 models scored lower under hand-written per-model prompts. The hand-written-prompt-tuning branch is empirically closed. Two major operational findings during execution: (a) `MEDIA_RESOLUTION_HIGH` is video-blocked on Gemini 2.5 Flash and Pro — an undocumented API restriction. (b) Molmo 2's vLLM frame budget is `max_model_len`-proportional, NOT a hardcoded cap — at `max_model_len=24576 --media-io-kwargs num_frames=120` on H100, Molmo 2 renders ~130 frames per call (3.5× first-pass bandwidth). The only real within-study win: Molmo 2's `task_understanding` axis jumped +1.069 from the forensic_v3 prompt's mandatory overview structure.
- [ ] **[Capability ceiling pass 3 via gepa-adk](entities/gepa-adk.md)** — **pre-registered G1-G4 sketch committed 2026-04-11**, not yet run. Evolve candidate prompts against the existing 5-axis judge via Alberto's own [`gepa-adk`](entities/gepa-adk.md) package (evolutionary prompt optimization built on Google ADK). Directly adjudicates the "bad prompts vs rubric ceiling" ambiguity from the pass-2 failure — if the evolved prompts beat the first-pass generic, we had headroom and hand-writing was bad; if they don't, the judge rubric is the ceiling. **Six open questions before pass 3 can execute** (documented in the [gepa-adk entity page's Open questions](entities/gepa-adk.md#open-questions-before-a-gepa--kt-integration)): vLLM LiteLLM path compatibility with ADK's `LlmAgent`, critic noise handling (judge uses T=0.7 + 3-sample mean), Vertex AI rate limits during evolution, seed strategy (first-pass generic vs minimal), output schema stability, holdout dataset source. The first question is a 15-min laptop verification; the rest are design decisions that don't need pod time to settle.
- [ ] **Finetune study branch** — with hand-written prompt-tuning empirically closed for Molmo 2, training is the only remaining lever for Molmo 2 improvement. Gemma 4 via [Unsloth](entities/unsloth.md) + keyframe-decomposed video dataset is the cheapest iteration path (Unsloth doesn't support video natively, only keyframes). Molmo 2 via HF transformers + peft direct is the only path for Molmo 2 specifically (Unsloth doesn't support the custom Molmo 2 architecture). Sketch committed in [raw/unsloth-research.md](../raw/unsloth-research.md).
- [ ] Expand to AgentNet (OpenCUA) for a follow-up run with pyautogui ground truth (programmatic action verification), not just LLM-as-judge scoring. Largest methodological upgrade available.

## Open questions — most resolved by first pass

1. ~~**Which dataset?**~~ → psai (MIT-licensed, per-file fetchable, 71/29 browser/computer split, 10-chunk median on browser tasks).
2. ~~**Which model variants?**~~ → Molmo 2-8B (tested), Gemma 4-26B A4B + 31B dense, Gemini 2.5 Flash + 2.5 Pro. Gemini 3.x unreachable on `<GCP_PROJECT_ID>`. Gemma 4 E-series skipped to control vision-encoder confound.
3. ~~**Evaluation axis.**~~ → Free-form description scored by LLM-as-judge on a 5-axis rubric. Structured output descoped after a manual Molmo 2 test showed format tax (misidentified OBS+Word as "Open Interpreter" under xgrammar).
4. ~~**Gemini access path.**~~ → Vertex AI ADC via `google-genai` SDK direct. **LiteLLM's Vertex AI adapter silently drops video content** — do not use LiteLLM for Gemini video targets. LiteLLM works fine for `hosted_vllm/` open-model targets.
5. ~~**Serving infra.**~~ → vLLM 0.19 OpenAI-compat server with the sibling project's proven flag set. vLLM 0.11 does not have Molmo 2 in its registry and silently falls back to text-only mode.

**New open questions from the first pass**:

6. **Is the Gemini Pro / Gemma 31B / Gemma 26B A4B MoE gap (3.82 → 3.67 → 4.15) stable under a secondary judge?** If the n=20 per-axis CI of ~0.3 holds, the Gemma 31B vs A4B MoE ranking (0.15 gap) is not statistically significant.
7. **Where does Molmo 2 reach if sampled at 2 FPS as the paper intended?** Same question for `media_resolution=HIGH` on Gemini 3.x if we ever get access.
8. **Does the format-tax effect we saw on Molmo 2 exist on Gemini / Gemma too?** Not measured — descoped. Structured output quality concept page flagged this as the first public VLM format-tax data that could be published as a contribution; still pending.

## Related projects (sibling kts)

- **`../vllm-kt`** — TurboQuant + KV cache compression + multimodal KV cache knowledge base. Different focus, different primitives, same author. Do not cross-reference into it; each wiki is self-contained.
- **`../molmo-video-analyzer`** — the actual working code being built. This wiki is the *research and methodology* layer; that repo is the *execution* layer. This wiki may include runbook references that point back to scripts in that repo.

## Scope and non-goals

**In scope**:
- Off-the-shelf VLMs (no training, no fine-tuning)
- Open datasets (no proprietary corpus)
- Native video input where models support it, frame sampling where they don't
- Local serving on RTX 4090 / RunPod H100, plus Gemini API

**Out of scope**:
- Audio (Molmo and Gemma 4 are vision-only; defer audio to a separate study)
- Model training or fine-tuning
- Agent-as-a-system evaluation (this study measures *perception*, not task completion)
- TurboQuant / KV cache compression (lives in `../vllm-kt`)
