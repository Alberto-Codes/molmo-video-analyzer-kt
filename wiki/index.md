# Index

Central catalog of all wiki pages. Read this first when querying.

## Overview

- [Overview](overview.md) — Study goal, status, open questions

## Studies

- **[VLM computer-use comparison (first pass)](studies/vlm-computer-use-comparison.md)** — apples-to-apples protocol on computeruse-data-psai. **First pass complete (2026-04-10)**: Gemini 2.5 Pro 4.52 > Flash 4.15 > Gemma 4-31B 3.82 > Gemma 4-26B A4B 3.67 > **Molmo 2-8B 2.02**. Molmo 2 fails catastrophically on computer-use video, directly disconfirming the paper's "beat Gemini 3 Pro on video tracking" claim for UI content. Pending: secondary judge reliability check on the 96 Gemini-target chunks.
- **[VLM computer-use capability ceiling (pass 2)](studies/vlm-computer-use-capability-ceiling.md)** — **Executed 2026-04-11. H1-H4 all failed.** 4 of 5 models scored WORSE under hand-written per-model prompts. Gemini 2.5 Pro −0.442, Gemma 4-26B A4B −0.640, Gemini 2.5 Flash −0.177, Gemma 4-31B −0.092, Molmo 2-8B +0.033 (flat). Only H5 (Pro stays #1) survived. Two major operational findings during execution: (a) `MEDIA_RESOLUTION_HIGH` is **video-blocked** on Gemini 2.5 Flash and Pro (`400 INVALID_ARGUMENT: "only for single images"`), invalidating one of the main ceiling levers; (b) Molmo 2's frame budget is `max_model_len`-proportional, not hardcoded — H1a confirmed: at `max_model_len=24576 --media-io-kwargs num_frames=120` on H100, Molmo 2 renders 120 frames per 60s chunk (3.5× first-pass bandwidth). The one real win: Molmo 2 task_understanding jumped +1.069 from the forensic_v3 prompt's mandatory overview structure. **Pass 3 pre-registered via [gepa-adk](entities/gepa-adk.md)** (G1-G4) — adjudicates whether pass-2 failure was bad prompts or rubric ceiling. Not yet run.
- [TQ video quality impact study](studies/tq-video-quality-impact.md) — **stub**, follow-up to the primary. Does TurboQuant KV compression degrade VLM video quality? First empirical datapoint in the TQ ecosystem. Hypotheses pre-registered.

## Entities

### Models

- [Molmo 2](entities/molmo-2.md) — Ai2's open VLM family. Qwen3 + SigLIP 2. Paper arXiv:2601.10611. 81 tok/frame, 2 FPS default, 128/384 max frames. **Tested against Gemini 3 Pro (discontinued), not 3.1 Pro.** All video training is natural-scene.
- [Gemma 4](entities/gemma-4.md) — Google's open family. E2B/E4B (150M vision, audio) vs 26B MoE / 31B dense (550M vision, no audio). Video capped at 32 frames / 60s / 70 tok/frame.
- [Gemini](entities/gemini.md) — Closed frontier. 2.5 Flash/Pro (GA), 3.1 Pro (preview). **Gemini 3 Pro discontinued 2026-03-26.** Vertex AI path.

### Datasets

- **[computeruse-data-psai](entities/computeruse-data-psai.md)** — MIT-licensed MP4 dataset with task-level ground truth. **The primary dataset for the first study pass.**

### Tools

- [LiteLLM](entities/litellm.md) — unified transport across Vertex Gemini + vLLM open models. One `completion()` call, two provider prefixes.
- [Google ADK](entities/google-adk.md) — agent framework. LiteLlm wrapper is useful; eval framework is agent-trajectory-centric and skipped for this study.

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

## Prompts (per-model templates used in capability-ceiling pass 2)

Each is frontmatter-capped so it can be loaded by `scripts/run_harness.py --prompt-file` and `scripts/run_gemini_harness.py --prompt-file` (frontmatter is auto-stripped at load time).

- [prompts/molmo2-forensic-v3.md](prompts/molmo2-forensic-v3.md) — adapted from the sibling `molmo-video-analyzer` Experiment 030 forensic_v3 prompt. Numbered SOP with "END OF RECORDING" terminator. **Pass 2 finding**: this prompt's mandatory "state the overall goal" overview produces a +1.069 axis delta on Molmo 2's `task_understanding` — the single biggest axis win in the study — at the cost of slightly worse text_reading and hallucination.
- [prompts/gemma4-chat-template.md](prompts/gemma4-chat-template.md) — 5-section structured (application, text, actions, state, goal) designed to land cleanly inside Gemma 4's built-in `<|channel>thought<channel|>` reasoning phase. **Pass 2 finding**: hurt Gemma 4-26B A4B on action_accuracy (−0.997, the biggest single-cell drop in the study) — the MoE variant was prompted into plausible-looking confabulation. Gemma 4-31B dense resisted the confabulation mode, moved only −0.092.
- [prompts/gemini-structured-schema.md](prompts/gemini-structured-schema.md) — 5-section markdown with explicit "don't speculate" grounding rules. **Pass 2 finding**: gained +0.224 on Gemini 2.5 Pro's `hallucination_absence` but lost 0.985 on `task_understanding` — the judge penalizes grounded refusal relative to confident inference. Useful for production deployments where hallucination is a hard failure; wrong choice for description benchmarks.

## Scripts

- `scripts/schema.py` — Pydantic `VideoAnalysis` + `VideoAnalysisAnswerFirst` schema, `parse_freeform_to_video_analysis` regex parser
- `scripts/run_harness.py` — vLLM-target harness via LiteLLM, takes `--prompt-file` / `--manifest` / `--out-dir` for per-model runs
- `scripts/run_gemini_harness.py` — Gemini-target harness via google-genai direct (LiteLLM's Vertex AI adapter silently drops video), supports `--media-resolution` and `--thinking-budget`
- `scripts/run_judge.py` — primary judge via Gemini 2.5 Pro with resume-from mode. **Patched 2026-04-11** with per-call 180s timeout via `http_options` and incremental parquet writes after each row to prevent losing an entire run to a single tail-hang.
- `scripts/regen_psai_chunks.py` — idempotent dataset regen from the frozen manifest (runbook 03 steps 3+5 in one script, ~60s on a fast pod)
