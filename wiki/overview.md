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

**2026-04-10** — Project bootstrapped. Primitives being ingested before any run.

- [ ] Molmo 2 model card ingest
- [ ] Gemma 4 (focus: 26B MoE with vision) model card ingest
- [ ] Gemini video API surface (Vertex AI vs AI Studio paths)
- [ ] HF transformers video processing primitives
- [ ] vLLM video / multimodal serving primitives
- [ ] Computer-use dataset landscape (6 candidates)
- [ ] Image-vs-video tokenization concept
- [ ] Evaluation methodology (LLM-as-judge, structured metrics)
- [ ] Study methodology page (research question, protocol, scoring)
- [ ] Pod / env setup runbook (direnv pattern + GCP ADC)
- [ ] First run on N=5-10 clips

## Open questions (prioritized)

1. **Which dataset?** Candidates: OSWorld (369 tasks, verified), UI-Vision (83 apps, rich annotations), computeruse-data-psai (3,167 tasks, 17 GB — too big for EOD), OpenCUA / AgentNet, ScreenAgent, Screen Content Video (100 short clips). Decision pending dataset landscape review.
2. **Which model variants?** Molmo 2-8B (strongest; confirmed working on RTX 4090 in `../molmo-video-analyzer`) vs Molmo 2-4B. Gemma 4 E4B vs E2B vs 26B MoE (the 26B A4B variant has the most evidence so far). Gemini 2.5 Flash vs 2.5 Pro vs 3.0 Pro.
3. **Evaluation axis.** Open-ended description (LLM-as-judge) vs structured extraction (compare against dataset ground truth) vs both?
4. **Gemini access path.** AI Studio API key (simpler) vs Vertex AI ADC (production). User has GCP account; probably Vertex AI.
5. **Serving infra.** Reuse `../molmo-video-analyzer` pipeline (structured output, slower setup) vs bypass entirely and run single-prompt inference directly (simpler, less comparable). Study will likely use direct inference for the first pass and pipeline for the follow-up.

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
