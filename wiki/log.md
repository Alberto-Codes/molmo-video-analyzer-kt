# Log

## [2026-04-10] init | Wiki bootstrapped

Project scaffolded as sibling to `../vllm-kt`. Purpose: **empirical comparison of Molmo 2 / Gemma 4 / Gemini on computer-use video understanding** using open-source datasets.

### Scaffold

- `CLAUDE.md` — wiki schema, study-first orientation, direnv pattern for secrets
- `.envrc.example` — direnv template with HF_TOKEN, Gemini (AI Studio or Vertex AI paths), GCP project vars
- `.gitignore` — excludes `.envrc`, Obsidian workspace state, model output binaries, downloaded video
- `wiki/overview.md` — study goal, status checklist, open questions
- `wiki/index.md`, `wiki/log.md` — stubs
- `wiki/{studies,sources,entities,concepts,runbooks}/` — directory structure matching vllm-kt + new `studies/` dir for comparative studies
- `raw/`, `raw/assets/` — source document staging

### Next (primitive ingest)

Pending in priority order:
1. Molmo 2 HF model card → `raw/molmo2-hf-card.md` + `wiki/entities/molmo-2.md`
2. Gemma 4 HF model card (focus: 26B MoE A4B-it, the variant with existing evidence) → `raw/gemma4-hf-card.md` + `wiki/entities/gemma-4.md`
3. Gemini video API surface (Vertex AI + AI Studio paths) → `wiki/entities/gemini.md` + source pages for the docs
4. HF transformers video processing docs → `wiki/sources/hf-video-docs.md` + `wiki/concepts/video-tokenization.md`
5. vLLM multimodal serving docs → `wiki/sources/vllm-multimodal-docs.md`
6. Computer-use datasets landscape → `wiki/concepts/computer-use-datasets.md` + per-dataset entity pages for the top candidates
7. Image-vs-video processing concept page
8. Evaluation methodology concept (LLM-as-judge, structured metrics)

### Related context

Alberto's `../molmo-video-analyzer` is the execution project. This kt is the research/methodology layer. Study output will eventually become a page at `wiki/studies/vlm-computer-use-comparison.md`.

## [2026-04-10] ingest | Molmo 2 + Gemma 4 + Gemini entity pages

First primitive batch: the three VLM families at the center of the planned comparison study.

### Molmo 2

Ai2's open VLM, April 2026 release. Ingested from HF cards (`Molmo2-8B`, `Molmo2-4B`) and the release blog. License Apache 2.0.

- **Family**: 4B (Qwen3-4B backbone) / 7B (older) / 8B (Qwen3-8B, canonical) / 7B-O (Olmo-based, "fully open end-to-end")
- **Vision**: SigLIP 2 `so400m-patch14-384` across Qwen3-based variants
- **Differentiator**: native **pointing and tracking** with explicit 2D coordinate grounding. Unique vs Gemma 4 and Gemini (both text-only output).
- **Benchmark position**: 8B scores 63.1 on 15 academic benchmarks; Gemini 2.5 Flash 66.7, GPT-5 mini 65.0
- **Headline claim (from blog)**: **"beats proprietary systems like Gemini 3 Pro by a wide margin on video tracking"**. Falsifiable, testable, load-bearing for Ai2's open-vs-closed positioning. This is the single most consequential statement for the planned study.
- **Gaps**: token cost per frame undisclosed, max frames per request unstated, no computer-use/screen-recording benchmarks. Have to measure empirically.
- **Gotcha**: Qwen3-8B backbone means **`enable_thinking=false` is mandatory** or the model burns generation budget on internal thinking tags (same trap hit on Qwen3-4B in the sibling vllm-kt 2026-04-07 validation)

### Gemma 4

Google's open multimodal family, April 2026. Ingested from HF cards for all four variants (E2B, E4B, 26B A4B MoE, 31B dense). License Apache 2.0.

- **Family is not architecturally uniform**:
  - E2B/E4B: ~150M vision encoder, audio support, 128K context, 512 sliding window, dense with PLE
  - 26B MoE / 31B dense: ~550M vision encoder (**3.7× larger**), no audio, 256K context, 1024 sliding window, hybrid attention
- **Video handling**: frame sequences, max 60s at 1 FPS, vision token budget configurable (70/140/280/560/1120 per frame)
- **Vision quality NOT uniform** across the family — this is a real trap for any "Gemma 4" umbrella statement. E-series has a qualitatively smaller vision tower and may underperform on the same video vs 26B/31B for reasons that aren't just language-model strength.
- **Benchmarks**: strong on OCR (OmniDocBench 0.149), MATH-Vision (82.4%), MMLU Pro (82.6%), reasoning. **No video understanding benchmarks. No computer-use benchmarks.** Google positioned Gemma 4 as "text + image with video as a bonus".
- **Framework**: HF transformers is the documented primary path. vLLM works per vllm-kt's 2026-04-07 validation (Gemma 4 26B MoE + TurboQuant at 3.88× compression on RTX 4090) but is community-maintained, not Google-endorsed.
- **Gotcha**: multimodal order dependency — images/video MUST go before text in prompts or quality drops. Thinking tags emit as empty noise when disabled; use `processor.parse_response()` to strip.
- **Hardware**: E4B on RTX 4090, 26B MoE on 4090 with 4-bit quant, 31B dense on H100 only.

### Gemini

Closed frontier VLM. Ingested from AI Studio and Vertex AI video understanding docs.

- **Two access surfaces, one SDK**: `google-genai` Python client handles both AI Studio (env `GEMINI_API_KEY`) and Vertex AI (env `GOOGLE_GENAI_USE_VERTEXAI=true` + ADC). Swap via env var, no code change.
- **Video models** (Vertex AI list): Gemini 3.1 Pro (preview), 3 Flash (preview), 3.1 Flash-Lite (preview), **2.5 Pro (GA)**, **2.5 Flash (GA)**, 2.5 Flash-Lite (GA), 2.0 Flash Live (preview).
- **Recommended for study**: Gemini 2.5 Flash (GA, cheap, stable).
- **Video constraints**: 45-60 min max per request, default 1 FPS sampling, 100 MB inline / 20 GB File API upload, 9 video formats supported.
- **Token cost**: Gemini 3.1 ~70 tokens/frame, Gemini 2.5 ~258 tokens/frame; +32 tokens/sec for audio.
- **Cost estimate**: 30-clip study at 60s each on Gemini 2.5 Flash ≈ ~$0.04 total. Not budget-constrained.
- **Unique capability**: native audio-stream processing alongside video. Gemma 4 26B/31B and Molmo 2 are vision-only. Useful for narrated screen recordings; irrelevant for silent UI captures.
- **Naming ambiguity**: Molmo 2 blog says "beats Gemini 3 Pro". Vertex AI lineup has "Gemini 3.1 Pro" (preview) but no plain "Gemini 3 Pro". Need to resolve before claiming anything about the head-to-head result.
- **Gaps in fetched docs**: pricing numbers not embedded, `media_resolution` dial on Gemini 3 mentioned but not detailed, no computer-use benchmarks published.

### Files created

- `raw/molmo2-hf-card.md`
- `raw/gemma4-hf-cards.md`
- `raw/gemini-video-api-docs.md`
- `wiki/entities/molmo-2.md`
- `wiki/entities/gemma-4.md`
- `wiki/entities/gemini.md`
- `wiki/sources/molmo2-hf-card.md`
- `wiki/sources/molmo2-blog.md`
- `wiki/sources/gemma4-hf-cards.md`
- `wiki/sources/gemini-video-api-docs.md`

### Still pending (failed fetches or deferred)

- **HF transformers video_llms docs**: URL 404'd on v5.5.3 page, redirected to main; the main version also 404'd via raw.githubusercontent. Need to retry with a different path, or read from a local checkout.
- **vLLM multimodal docs**: 403'd on both `/latest/features/multimodal_inputs.html` and `/latest/models/supported_models.html`. Possibly rate-limited — retry later.
- **Gemini pricing page**: linked but not fetched. Need for absolute cost claims.
- **Molmo 2-7B-D card**: 401 gated, need HF auth
- **Computer-use dataset cards**: the 6 candidates from `molmo-video-analyzer/README.md` are all pending — deferred to next session.
- **Concept pages**: video tokenization, image-vs-video handling, LLM-as-judge, frame sampling strategies. Pending.
- **Tech-stack comparison page** (HF vs vLLM vs API serving for VLMs). Pending.
- **Runbook for direnv + GCP ADC**. Pending but scaffolded via `.envrc.example`.
- **Study page** itself (`wiki/studies/vlm-computer-use-comparison.md`). Not yet drafted.

### Cross-wiki note

This ingest deliberately does NOT cite into `../vllm-kt`. Each wiki is self-contained. Some of the same facts (Molmo 2 with TurboQuant, Gemma 4 NIAH) appear in both wikis with different framings: vllm-kt frames them as TurboQuant validation data; this wiki frames them as prior evidence of model capability. Same facts, different lens.
