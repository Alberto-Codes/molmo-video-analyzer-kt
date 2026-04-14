# Index

Central catalog of all wiki pages. Read this first when querying.

## Overview

- [Overview](overview.md) — Study goal, status, open questions

## Deliverables

- **[Open-Source VLM Evaluation Memo](studies/computer-use-vlm-evaluation-memo.md)** — **THE MASTER DELIVERABLE.** 4-6 page technical evaluation memo for CTO / leadership. Executive summary, single summary table, 6 key findings, recommendation, gaps, next steps. Draft — update with H200 Qwen2.5-VL results when available.

### Per-model summaries
- **[Molmo 2 — Model Evaluation Summary](studies/memo-molmo2.md)** — complete assessment. 2.02/5 apples-to-apples, 0.303 composite on 20 tasks. 4B > 8B. Best action recall but worst hallucination. Not viable standalone.
- **[Gemma 4 — Model Evaluation Summary](studies/memo-gemma4.md)** — complete assessment. 3.67-3.82/5 apples-to-apples, 0.379 composite. Open frontier. 71% fewer hallucinations than Molmo 2. The VLM of choice.

### Future directions
- **[Future Directions — Paths Beyond the Ceiling](studies/future-directions.md)** — 6 ranked options from "days" to "3-6 months": Qwen2.5-VL video mode, QLoRA fine-tune, `/v1/files` bug fix, encoder swap, Google wishlist, purpose-built screen-description model. Effort estimates, expected impact, risks, and the practical sequencing path.

### Per-study summaries
- **[Study 1: Apples-to-Apples Comparison](studies/memo-study1-apples-to-apples.md)** — 5 models, same protocol, LLM-as-judge. Three-tier result: closed (4.1-4.5) > open (3.7-3.8) > Molmo (2.0). Text reading is the differentiator.
- **[Study 2: Ceiling and Optimization](studies/memo-study2-ceiling-and-optimization.md)** — hand-written prompts (failed), GEPA evolution (+0.172), full ablation (temperature, prompt, frame, model size, hybrid). Vision encoder resolution is the binding constraint. Hybrid ceiling: 0.431.

## Studies

- **[VLM computer-use comparison (first pass)](studies/vlm-computer-use-comparison.md)** — apples-to-apples protocol on computeruse-data-psai. **First pass complete (2026-04-10)**: Gemini 2.5 Pro 4.52 > Flash 4.15 > Gemma 4-31B 3.82 > Gemma 4-26B A4B 3.67 > **Molmo 2-8B 2.02**. Molmo 2 fails catastrophically on computer-use video, directly disconfirming the paper's "beat Gemini 3 Pro on video tracking" claim for UI content. Pending: secondary judge reliability check on the 96 Gemini-target chunks.
- **[VLM computer-use capability ceiling (pass 2 + pass 3 local validation)](studies/vlm-computer-use-capability-ceiling.md)** — **Pass 2 executed 2026-04-11. H1-H4 all failed.** 4 of 5 models scored WORSE under hand-written per-model prompts. Gemini 2.5 Pro −0.442, Gemma 4-26B A4B −0.640, Gemini 2.5 Flash −0.177, Gemma 4-31B −0.092, Molmo 2-8B +0.033 (flat). Two major operational findings: (a) `MEDIA_RESOLUTION_HIGH` is **video-blocked** on Gemini 2.5 Flash and Pro; (b) Molmo 2's frame budget is `max_model_len`-proportional — H1a confirmed at num_frames=120. One real win: forensic_v3's mandatory overview structure jumped Molmo 2 task_understanding +1.069. **Pass 3 local validation (2026-04-11, RTX 4090)**: three back-to-back gepa-adk runs on Molmo 2-4B seeded with forensic_v3, varying only the reflection agent. Run 1 (llama3:8b): false +0.225 improvement from worked-example hallucinations. Run 2 (gpt-oss:20b via CPU offload): real prompt mutations that overfit trainset (+0.167) but regressed valset (−0.183), both rejected, forensic_v3 preserved. **Run 3 (gemma3:27b via CPU offload): real generalization win** — evolved prompt beats forensic_v3 by +0.109 per-item valset (down-train / up-val pattern). **Full-scale run** scaled to 12 train / 8 val / 5 max-iter using `gemma3:27b-ctx16k` (16K context variant required for 12-item reflection prompt): **+0.172 per-item valset improvement** (0.500 → 0.672, ~2.8σ) from a single one-sentence addendum to forensic_v3: *"Focus on the task goal; avoid describing irrelevant UI elements or background details."* Full-scale evolved prompt at [prompts/molmo2-evolved-full-pass3-local.md](prompts/molmo2-evolved-full-pass3-local.md). Reproducibility run (seed=43) in progress. Pass 3 on H100 for re-scoring on real Gemini judge still pending.
- [TQ video quality impact study](studies/tq-video-quality-impact.md) — **stub**, follow-up to the primary. Does TurboQuant KV compression degrade VLM video quality? First empirical datapoint in the TQ ecosystem. Hypotheses pre-registered.

## Entities

### Models

- [Molmo 2](entities/molmo-2.md) — Ai2's open VLM family. Qwen3 + SigLIP 2. Paper arXiv:2601.10611. 81 tok/frame, 2 FPS default, 128/384 max frames. **Tested against Gemini 3 Pro (discontinued), not 3.1 Pro.** All video training is natural-scene.
- [Gemma 4](entities/gemma-4.md) — Google's open family. E2B/E4B (150M vision, audio) vs 26B MoE / 31B dense (550M vision, no audio). Video capped at 32 frames / 60s / 70 tok/frame.
- [Gemma 4 — Feature Wishlist](entities/gemma-4-wishlist.md) — 7 prioritized feature requests for Google based on measured gaps. **None implemented today.** Top ask: higher-res encoder + UI training data. Includes vLLM support, token budget docs, thinking bypass, screen-OCR fine-tune.
- [Gemini](entities/gemini.md) — Closed frontier. 2.5 Flash/Pro (GA), 3.1 Pro (preview). **Gemini 3 Pro discontinued 2026-03-26.** Vertex AI path.

### Datasets

- **[computeruse-data-psai](entities/computeruse-data-psai.md)** — MIT-licensed MP4 dataset with task-level ground truth. **The primary dataset for the first study pass.**

### Tools

- [LiteLLM](entities/litellm.md) — unified transport across Vertex Gemini + vLLM open models. One `completion()` call, two provider prefixes.
- [Google ADK](entities/google-adk.md) — agent framework. LiteLlm wrapper is useful; eval framework is agent-trajectory-centric and skipped for this study.
- **[vLLM /v1/files endpoint (PR #39003)](entities/vllm-files-endpoint.md)** — Alberto's PR adding OpenAI-compatible file upload to vLLM. **Solves the base64 video bloat** that blocks Qwen2.5-VL and UI-TARS from using video mode on 4090 (19K tokens overflow 4K context). Server-side decoding eliminates the inflation. Branch: `feat/direct-multipart-video-upload`, locally available. **The #1 infrastructure dependency for single-model video VLM serving.**

### GUI-Specialist Models

- **[UI-TARS-1.5](entities/ui-tars.md)** — ByteDance Seed's GUI agent model (`ByteDance-Seed/UI-TARS-1.5-7B`). Qwen2.5-VL fine-tune for screen understanding + action grounding. **49.6% ScreenSpot-Pro** at 7B (SOTA for the size class). Apache 2.0, ~16 GB BF16, runs on vLLM. **Could replace the entire olmOCR + Gemma 4 hybrid pipeline** with a single model — needs testing on our psai clips. Inherits Qwen2.5-VL's OCR backbone (95.7% DocVQA).

### OCR / Pipeline components

- **[olmOCR](entities/olmocr.md)** — Ai2's document OCR model (`allenai/olmOCR-2-7B-1025`). Qwen2.5-VL-7B fine-tune operating at **1288px resolution** (3.3× Molmo's 384²). 82.4 on olmOCR-Bench. **Key component for the hybrid OCR+VLM pipeline** that addresses the vision encoder resolution bottleneck identified in the ceiling study. Apache 2.0, FP8 variant fits on RTX 4090 at ~8 GB. Architecturally unrelated to Molmo despite both being Ai2 products.

### Sibling projects

- **[molmo-video-analyzer (sibling project)](entities/molmo-video-analyzer-project.md)** — Alberto's working Molmo 2 video analysis pipeline at `../molmo-video-analyzer`. **The kt exists to ground this project.** Ingested 2026-04-10 with proven vLLM flag set, OpenAI SDK `video_url` transport pattern, and Exp 030/031/032 psai baselines.

### Finetuning tools (future work)

- **[Unsloth](entities/unsloth.md)** — Triton-kernel-fused LoRA/QLoRA trainer. 2× faster, 70% less VRAM than stock HF for supported models. Gemma 3/4, Qwen 2.5/3 VL, Llama 3.2 Vision, Pixtral — **no Molmo 2, no video input** (single-image/multi-image only). For our follow-up finetune study: Gemma 4 via Unsloth + keyframe-decomposed video data is the recommended path. For Molmo 2 or native video: HF transformers + peft directly instead. Research notes in [raw/unsloth-research.md](../raw/unsloth-research.md).

### Prompt evolution tools

- **[gepa-adk](entities/gepa-adk.md)** — Alberto's own package for evolving Google ADK agent instructions via genetic algorithm + critic-scored Pareto selection. Built on the [GEPA paper](https://arxiv.org/abs/2507.19457). **Supports multimodal video inputs and custom critics out of the box** — directly enables a pass-3 rematch of the capability-ceiling study, where instead of hand-writing per-model prompts (which failed in pass 2) we evolve them against the existing 5-axis judge as the critic. Research notes + pre-registered G1-G4 sketch in [raw/gepa-adk-research.md](../raw/gepa-adk-research.md).

### Vision encoders

- [SigLIP 2](entities/siglip2.md) — Google DeepMind, Feb 2025. Molmo 2's vision tower (So400m/14 at 384²). Training data has no UI/screen-capture augmentation; higher-resolution variants (512², NaFlex) exist but Molmo 2 didn't use them.

## Sources

- [Molmo 2 HF cards](sources/molmo2-hf-card.md) — `allenai/Molmo2-8B`, `allenai/Molmo2-4B`
- [Molmo 2 blog post](sources/molmo2-blog.md) — Ai2 release announcement
- [Molmo 2 paper (arXiv:2601.10611)](sources/molmo2-paper.md) — full methodology, exact video tracking numbers, vision encoder details
- [Gemma 4 HF cards](sources/gemma4-hf-cards.md) — all four variants
- [Gemini video API docs](sources/gemini-video-api-docs.md) — AI Studio + Vertex AI surfaces

## Concepts

- [Video tokenization across VLMs](concepts/video-tokenization.md) — cross-model frame budgets and sampling rates. Molmo 2 defaults to 2× FPS of Gemini/Gemma.
- [HF transformers vs vLLM for video](concepts/hf-vs-vllm-for-video.md) — decoder backend differences (torchcodec vs cv2), model coverage asymmetry, decoder-equalization strategy.
- [Computer-use datasets landscape](concepts/computer-use-datasets-landscape.md) — survey of 6 datasets, ranking, why psai won.
- **[LLM-as-judge methodology](concepts/llm-as-judge.md)** — bias taxonomy, calibration strategies, reliability protocol. Grounded in Zheng et al, CALM, arXiv:2506.13639. **Defends Gemini 2.5 Pro judge choice + secondary-judge reliability check.**
- **[Computer-use evaluation benchmarks landscape](concepts/computer-use-evaluation-benchmarks.md)** — 14 benchmarks surveyed. **GUI-World (ICLR 2025), ARGUS (ICCV 2025), VideoGUI (NeurIPS 2024) are the three to borrow from.** Rewrites the study methodology.
- **[Structured output for VLM video](concepts/structured-output-for-vlm-video.md)** — `response_format` mechanics across Gemini Vertex / vLLM / LiteLLM. Multimodal + schema combo is untested on vLLM — smoke test required.
- **[Video-to-action schemas](concepts/video-to-action-schemas.md)** — minimal unified JSON schema (5 top-level + 10 per-step fields, 14-verb action vocab). Intersection of Mind2Web, Playwright-MCP, Gemini timestamps, VideoGUI hierarchy, and Whisper/VTT. Compatible with downstream Playwright / transcript / SOP pipelines.
- **[Evaluation frameworks for VLM computer-use](concepts/eval-frameworks.md)** — DeepEval (pytest-native, Ollama judge, custom scorers) + LangFuse (MIT, self-hosted dashboards) + ADK eval layer (trajectory). Replaces $25/day Gemini judge with local Gemma 3-27B (kappa=0.812). Hallucination filtering via MARINE (1.98x overhead, plug-and-play). Full recommended stack for CI/CD eval pipeline.
- **[Structured output quality literature](concepts/structured-output-quality.md)** — text-LLM format tax literature review. Tam 2024 / dottxt rebuttal / JSONSchemaBench / Format Tax 2026. **Reasoning-first field ordering is the single biggest published mitigation.** Zero VLM / video-VLM prior art — smoke test would produce first public data.
- **[Pydantic schema cross-engine compatibility](concepts/pydantic-schema-cross-engine-compatibility.md)** — feature matrix for Gemini / xgrammar / OpenAI. `Optional[object]` on `Action.value` is a landmine — recommend flattening to explicit per-type fields.

## Runbooks

- **[00 — Runbook execution order](runbooks/00-runbook-order.md)** — overview of the 8-runbook sequence with laptop-first vs RunPod-only execution strategies
- [01 direnv + GCP setup](runbooks/01-direnv-gcp-setup.md) — laptop-side auth (Vertex AI ADC + HF token)
- [02 RunPod pod bootstrap](runbooks/02-runpod-pod-bootstrap.md) — fresh H100 pod setup with uv venv
- [02a Laptop dev alternative](runbooks/02a-laptop-dev-alternative.md) — RTX 4090 local setup (smoke test + 2 of 3 open models)
- [03 Dataset sampling](runbooks/03-dataset-sampling.md) — psai 20-clip manifest with ffprobe duration check
- [04 vLLM serving](runbooks/04-vllm-serving.md) — 3 open models on 3 ports, sequential on 4090 / possibly simultaneous on H100
- [05 Smoke test](runbooks/05-smoke-test.md) — 2×2×3 matrix (5 clips × 3 models × 2 formats × 2 orderings), go/no-go decision
- [06 Harness execution](runbooks/06-harness-execution.md) — full 100-call study run across all 5 model variants
- [07 Judge scoring](runbooks/07-judge-scoring.md) — primary (Gemini 2.5 Pro) + secondary (GPT-4o) with self-preference check. **Patched 2026-04-11** with `REQUEST_TIMEOUT_SEC=180` + incremental parquet saves after a row-239 hang almost lost a 40-minute run.
- [10a Capability-ceiling prerequisite verifications](runbooks/10a-prerequisite-verifications.md) — pre-flight checks for Molmo 2 FPS override (H1a) and Gemma 4 chat template. Laptop-only. Gates the capability-ceiling study. Executed 2026-04-10, corrected 2026-04-11 post-pod (Molmo 2 frame budget is `max_model_len`-proportional, not hardcoded).
- **[13 H200 Platform Setup for VLM Computer-Use](runbooks/13-h200-platform-setup.md)** — per-model vLLM serving commands for H200 141 GB. Quick reference table, coexistence budgets, best prompt, all gotchas. **Give this to platform.**
- **[12 H100 Pass-3 GEPA Evolution + Cross-Model Ceiling](runbooks/12-h100-pass3-evolution.md)** — the next run. Three workstreams: (1) GEPA evolution on Molmo 2-8B, (2) GEPA evolution on Gemma 4-26B A4B, (3) full 20-task cross-model eval with programmatic scorer. All local, no GCP. VRAM budgets, step-by-step serving commands, success criteria. ~3-4 hours estimated pod time.

## Prompts (per-model templates used in capability-ceiling pass 2)

Each is frontmatter-capped so it can be loaded by `scripts/run_harness.py --prompt-file` and `scripts/run_gemini_harness.py --prompt-file` (frontmatter is auto-stripped at load time).

- [prompts/molmo2-forensic-v3.md](prompts/molmo2-forensic-v3.md) — adapted from the sibling `molmo-video-analyzer` Experiment 030 forensic_v3 prompt. Numbered SOP with "END OF RECORDING" terminator. **Pass 2 finding**: this prompt's mandatory "state the overall goal" overview produces a +1.069 axis delta on Molmo 2's `task_understanding` — the single biggest axis win in the study — at the cost of slightly worse text_reading and hallucination.
- [prompts/gemma4-chat-template.md](prompts/gemma4-chat-template.md) — 5-section structured (application, text, actions, state, goal) designed to land cleanly inside Gemma 4's built-in `<|channel>thought<channel|>` reasoning phase. **Pass 2 finding**: hurt Gemma 4-26B A4B on action_accuracy (−0.997, the biggest single-cell drop in the study) — the MoE variant was prompted into plausible-looking confabulation. Gemma 4-31B dense resisted the confabulation mode, moved only −0.092.
- [prompts/gemini-structured-schema.md](prompts/gemini-structured-schema.md) — 5-section markdown with explicit "don't speculate" grounding rules. **Pass 2 finding**: gained +0.224 on Gemini 2.5 Pro's `hallucination_absence` but lost 0.985 on `task_understanding` — the judge penalizes grounded refusal relative to confident inference. Useful for production deployments where hallucination is a hard failure; wrong choice for description benchmarks.
- [prompts/molmo2-evolved-gemma3-27b-pass3-local.md](prompts/molmo2-evolved-gemma3-27b-pass3-local.md) — GEPA-evolved prompt from validation run 3. Radical simplification of forensic_v3 (half length, drops SOP structure, adds anti-hallucination). +0.109 valset on 3 items; methodologically interesting but superseded by the full-scale run.
- **[prompts/molmo2-evolved-full-pass3-local.md](prompts/molmo2-evolved-full-pass3-local.md)** — **GEPA-evolved prompt from the full-scale pass-3 local run** (12 train / 8 val). forensic_v3 + one-sentence task-focus addendum: *"Focus on the task goal; avoid describing irrelevant UI elements or background details."* **+0.172 per-item valset (~2.8σ)**. The recommended starting point for pod-side Gemini 2.5 Pro re-scoring.

## Scripts

- `scripts/schema.py` — Pydantic `VideoAnalysis` + `VideoAnalysisAnswerFirst` schema, `parse_freeform_to_video_analysis` regex parser
- `scripts/run_harness.py` — vLLM-target harness via LiteLLM, takes `--prompt-file` / `--manifest` / `--out-dir` for per-model runs
- `scripts/run_gemini_harness.py` — Gemini-target harness via google-genai direct (LiteLLM's Vertex AI adapter silently drops video), supports `--media-resolution` and `--thinking-budget`
- `scripts/run_judge.py` — primary judge via Gemini 2.5 Pro with resume-from mode. **Patched 2026-04-11** with per-call 180s timeout via `http_options` and incremental parquet writes after each row to prevent losing an entire run to a single tail-hang.
- `scripts/regen_psai_chunks.py` — idempotent dataset regen from the frozen manifest (runbook 03 steps 3+5 in one script, ~60s on a fast pod)
- `scripts/adk_molmo_compat.py` — **`MolmoFriendlyLiteLlm`** drop-in replacement for ADK's `LiteLlm`. Collapses `role="system"` messages into a prefix on the first user message to work around Molmo 2's Qwen3 chat template rejecting system roles. Required for any ADK ⇄ Molmo 2 integration (ADK's `_IdentityLlmRequestProcessor` unconditionally appends a system message that Molmo 2 rejects with `400 "Conversation roles must alternate"`). Validated 2026-04-11 on text + multimodal video paths.
- `scripts/run_gepa_molmo_minimal.py` — 2-video 1-iteration smoke test for the gepa-adk ⇄ ADK ⇄ vLLM ⇄ Molmo wiring. Used to de-risk the pass-3 harness before scaling up.
- `scripts/run_gepa_molmo_pass3.py` — **pass-3 local validation harness** (6-train / 3-val). Ran 3 times on 2026-04-11 varying reflection agent (llama3:8b, gpt-oss:20b, gemma3:27b).
- `scripts/run_gepa_molmo_pass3_full.py` — **full-scale pass-3 harness** (12-train / 8-val / 5-iter). Category-balanced split of the entire first-pass 20-task psai manifest. Uses `gemma3:27b-ctx16k` reflector (16K-context Ollama variant). `GEPA_SEED` env var for reproducibility runs. Produced the **+0.172 valset improvement** result. Full writeup in the [capability-ceiling study](studies/vlm-computer-use-capability-ceiling.md#full-scale-local-pass-3-2026-04-11-rtx-4090).
