# Log

## [2026-04-12] research | GUI VLM landscape + eval frameworks + hallucination filtering

Four parallel research sweeps to strengthen the open-source computer-use position:

**1. GUI-specialist VLMs**: Found **UI-TARS-1.5-7B** (ByteDance, Apache 2.0) — a Qwen2.5-VL fine-tune purpose-built for GUI understanding. 49.6% ScreenSpot-Pro (7B SOTA), 94.2% ScreenSpot-V2. Single model that could replace our entire olmOCR + Gemma 4 hybrid pipeline. Also found: Qwen3-VL-32B (61.8% ScreenSpot-Pro, best open model for GUI but needs H100), GUI-Actor-7B (MIT, Microsoft, 47.7% with verifier), OmniParser V2 (YOLO+Florence-2 preprocessing). Wiki: `wiki/entities/ui-tars.md`.

**2. Eval frameworks**: DeepEval (Apache 2.0, 14.7K stars, pytest-native, Ollama judge, custom BaseMetric) is the recommended runner. LangFuse (MIT, 24.8K stars, self-hostable) for score tracking dashboards. ADK's `google.adk.evaluation` for trajectory-level eval. This stack replaces the $25/day Gemini judge cost entirely. Wiki: `wiki/concepts/eval-frameworks.md`.

**3. Judge models**: Per "Judge's Verdict" paper (54 LLMs, Oct 2025): Gemma 3-27B (kappa=0.812, already in Ollama) EXCEEDS typical human-human agreement. Qwen3-30B-A3B (3B active MoE) is the single closest to human judgment patterns. Both run locally.

**4. Hallucination filtering**: MARINE (ICML 2025) is the top inference-time method — 1.98x overhead, DETR + object detection grounds VLM output in actually-detected items. Training-free, plug-and-play. Woodpecker (6-10x) for strongest correction. VCD gains on POPE are misleading per NeurIPS 2025 "Mirage" paper.

**Revised CTO answer (pre-experiment)**: Projected UI-TARS-1.5-7B as single-model replacement.

**UI-TARS experiment result (2026-04-12)**: **FAILED.** UI-TARS-1.5-7B scored 0.000 composite on our 5 psai clips — 26.2 hallucinations/clip despite 0.539 app recall. Root cause: UI-TARS is an AGENT model (trained to ACT on GUIs) not a DESCRIPTION model (trained to DESCRIBE recordings). ScreenSpot-Pro benchmarks measure element localization, not observation narration. **The hybrid olmOCR + Gemma 4 pipeline (0.431 composite) remains the best open-source approach.** GUI agent benchmarks do NOT predict description performance.

**DeepEval integration (2026-04-13)**: wired `programmatic_scorer.py` as DeepEval `BaseMetric` (`scripts/eval_metrics.py` + `scripts/test_computer_use.py`). Sub-second, deterministic, CI-ready: `deepeval test run scripts/test_computer_use.py`. 12 tests, no LLM calls. Pass rate 30% at 0.2 threshold.

**MARINE hallucination filter (2026-04-13)**: tested Option B (prompt-grounding with olmOCR text). **Made things worse** (0.231 vs 0.421 ungrounded). Full MARINE incompatible with vLLM. Split-scoring remains correct.

**20-task expansion (2026-04-13)**: Molmo 2-4B on full first-pass 20-task manifest: **0.303 composite** (vs 0.341 on 5 clips). BROWSER 0.337 > COMPUTER 0.269. 4 clips scored > 0.5. One outlier at 23 hallucinations.

**Final CTO answer**: "The hybrid pipeline — olmOCR for text reading + Gemma 4 for action understanding — is the best open-source approach at 0.431 composite. Single-model solutions either can't read text (Molmo 2, Gemma 4 alone) or can't describe recordings (UI-TARS, GUI agent models). The pipeline runs locally on a single GPU, costs $0/day, and uses DeepEval + Gemma 3-27B for evaluation instead of Gemini."

Raw research: `raw/gui-vlm-landscape-research.md`.

---

## [2026-04-11] ingest | olmOCR — Ai2's document OCR model for hybrid pipeline

Ingested `allenai/olmOCR-2-7B-1025` (Apache 2.0, Qwen2.5-VL-7B fine-tune, 1288px resolution, 82.4 on olmOCR-Bench). Key relevance: operates at 3.3× the resolution of Molmo 2's SigLIP 2 encoder, specifically trained to read text in document images. Architecturally unrelated to Molmo despite both being Ai2 products ("olm" = OLMo branding, not Molmo).

**Action**: designed as the OCR component of the hybrid OCR+VLM pipeline that addresses the vision encoder resolution bottleneck identified in the ceiling study. Pipeline: extract keyframes → olmOCR reads all text → Gemma 4 describes actions → text LLM merges into grounded step-by-step.

Added as workstream 4 in [runbook 12](runbooks/12-h100-pass3-evolution.md). Can also run sequentially on 4090 (olmOCR FP8 at 8 GB, then swap to Gemma 4 at 22 GB).

Wiki: `wiki/entities/olmocr.md` + index updated with new "OCR / Pipeline components" section + runbook 12 updated with WS4.

**Hybrid pipeline validated locally on RTX 4090**: sequential olmOCR FP8 (keyframe OCR, 2.9s/frame) → Gemma 4 AWQ-4bit (action descriptions, 20s/clip) → programmatic scorer. **Result: 0.431 composite** — 14% above the best single-model approach (Gemma 4 alone: 0.379). 3 of 5 clips broke the 0.5 barrier. Key: olmOCR provides 69% app keyword recall (vs VLMs' 41-45%) with near-zero hallucination. An LLM merge step (llama3:8b) HURT quality (0.194) — the winning approach is to score OCR and VLM outputs independently and combine scores. olmOCR + Molmo 2-4B also tested: **0.331 composite** — Molmo 2 has higher action recall (0.433 vs Gemma 4's 0.333) but 3× the hallucinations (4.6 vs 1.6). Molmo 2 wins individual clips where it doesn't hallucinate but is too inconsistent for a reliable pipeline. A hallucination filter (cross-reference actions against OCR text) could unlock Molmo 2's action advantage.

Scripts: `scripts/run_olmocr_keyframes.py`, `scripts/merge_ocr_vlm.py`, `scripts/run_fresh_eval.py`, `scripts/prompt_sweep.py`, `scripts/programmatic_scorer.py`.

---

## [2026-04-11] study | Gemma 4-26B A4B local ceiling study — cross-model comparison via programmatic scorer

Replicated the Molmo 2 exercise suite on Gemma 4-26B A4B MoE (AWQ-4bit) on the 4090. Required a custom vLLM image (`localhost/vllm-gemma4:latest`) with transformers 5.5.3 (standard image ships 4.57.6 which doesn't recognize `gemma4` architecture). Ran 3 prompts × 3 temperatures = 9 configs on the same 5 fresh psai clips, scored by the programmatic scorer.

**Headline: Gemma 4-26B beats Molmo 2-4B by 11% on composite (0.379 vs 0.341) with 71% fewer hallucinations (1.2 vs 4.2).** The 550M vision encoder resolves enough UI detail to make grounded claims where Molmo's 150M SigLIP 2 confabulates.

**Temperature flip.** Gemma 4's best config is `app_focused` at **t=0.7** (0.379), NOT t=0 (0.343). The bigger encoder gives enough signal that higher temperature adds useful diversity. This is the **opposite** of Molmo (t=0 was best because its weak encoder meant higher temp = more hallucination). **Optimal temperature is a function of encoder quality.**

**`app_focused` wins universally.** Same 386-char prompt beats the 961-char evolved forensic_v3 variant on both Molmo AND Gemma 4. Prompt structure is model-agnostic.

**GEPA deferred.** Gemma 4 at 0.85 util uses 22+ GB of 24 GB, leaving no room for Ollama reflection. Reducing to 0.75 fails with KV cache OOM. Prompt evolution needs an H100.

Wiki updated: `wiki/entities/gemma-4.md` with full sweep table, cross-model comparison, and operational notes.

---

## [2026-04-11] study | Molmo 2 ceiling study — complete ablation via programmatic scorer

Follow-up to the pass-3 evolution runs. Built a deterministic programmatic scorer (`scripts/programmatic_scorer.py`) that measures app_recall, action_recall, and hallucination count against ground-truth psai events. Downloaded 5 fresh psai clips (3 BROWSER + 2 COMPUTER, never seen during evolution). Ran a complete ablation: temperature sweep, frame-budget sweep (max_model_len 2048/4096/8192), and **Molmo 2-8B vs 4B comparison**.

**Key findings:**
- **Temperature=0 is the single biggest lever.** Composite 0.201 at t=0 vs 0.091 at default — 2.2× gain from config alone, larger than the prompt evolution delta.
- **`frequency_penalty` crashes vLLM on Molmo 2.** fp=0.5+ triggers CUDA assertion errors. vLLM bug. 15-step prompt limit used instead.
- **Frame budget is a dead lever.** max_model_len=4096 (22 frames) ≡ 8192 (45 frames). More frames don't help.
- **Molmo 2-8B is NOT better than 4B.** 8B hallucinates 2× more (8.8 vs 4.2 per clip), composite 0.188 vs 0.218. The larger LM confabulates more confidently from the same ambiguous vision encoder output. 4B's smaller capacity acts as natural regularization.
- **The ceiling is the vision encoder (SigLIP 2 So400m/14 at 384²).** Neither language model capacity, nor frame count, nor prompt engineering can compensate for what the encoder physically cannot resolve — UI text smaller than ~20px.
- **Best single-clip result: 0.500 composite** — WordReference Italian dictionary lookup. Correctly identified the app, the search term, and the language pair. This is the absolute ceiling.
- **Category ceiling confirmed:** simple text-focused web (0.3-0.5) > desktop apps (0.1-0.3) > complex web navigation (~0.0).

Also ran a 5-prompt variant sweep (`scripts/prompt_sweep.py`) scored deterministically. **`app_focused` (386 chars) ties `evolved_full` (961 chars) at ~0.34 composite** — prompt length and SOP formatting don't matter, what matters is telling the model what to identify. Explicit anti-hallucination ("zero tolerance") **backfires** (makes the model too cautious, worst of all 5). Total optimization journey from defaults: **0.091 → 0.341 = 3.7× improvement** (temperature is 60% of the gain, prompt is 40%).

Scripts shipped: `scripts/programmatic_scorer.py`, `scripts/run_fresh_eval.py`, `scripts/prompt_sweep.py`. Fresh data: `raw/datasets/psai-fresh-test/`. Wiki updated: `wiki/entities/molmo-2.md` with complete ablation table, use-case map, prompt sweep results, and operational recommendation (`app_focused` prompt at t=0).

---

## [2026-04-11] run | Pass-3 local validation + full-scale evolution on RTX 4090 — gepa-adk ⇄ Molmo 2-4B

Three scaled-down gepa-adk runs against a real Molmo 2-4B vLLM target on the workstation 4090 to de-risk the pod-side pass 3. Shared topology across all three runs: Molmo 2-4B target (`gpu_memory_utilization=0.67 --max-model-len 4096`), llama3:8b text-only 5-axis-rubric critic with ground-truth events embedded as `expected`, 6-train / 3-val / 3-iter seeded from forensic_v3. **Only the reflection agent varied**, isolating its contribution cleanly.

**Run 1 (llama3:8b reflection)** — reflection hallucinated worked-example outputs on all 3 iterations (`"I'm the reflection_agent!\n\n**Overview paragraph:**..."`), never produced a prompt-shaped mutation. Critic was nevertheless fooled into scoring the result higher than forensic_v3 for two compounding reasons (surface-structure reward + trainset leakage via apple.com content bleeding into the "instruction"). `improvement=+0.225` on the reported score, but entirely spurious. Methodology failure. Artifact: `raw/gepa-pass3/run_20260411T215254Z.json`.

**Run 2 (gpt-oss:20b reflection via Ollama CPU partial offload)** — same loop, reflection swapped to the gepa-adk default. gpt-oss:20b at 13 GB does not fit alongside vLLM's 16 GB reservation, but Ollama auto-splits to ~5.7 GB GPU / ~16 GB CPU; calls take ~2–3 min each. **Reflection now produces actual imperative prompt mutations** (iter 1: `"**Component Text to Improve**\n\nYou are a senior te..."`, iter 2: `"You are a senior technical writer tasked with docu..."`). Both candidates improved trainset (+0.088, +0.167) but regressed valset (−0.208, −0.183) → textbook overfitting at 6 trainset items → patience=2 early-stopped at iter 2, `improvement=0.0`, forensic_v3 preserved. Artifact: `raw/gepa-pass3/run_20260411T222231Z.json`.

**Run 3 (gemma3:27b reflection via Ollama CPU partial offload)** — experiment prompted by the question "would Gemma 4 as reflector do better?" Real Gemma 4 isn't in Ollama; `gemma3:27b` is the closest Gemma-family proxy on disk. At 17 GB it splits ~6.2 GB GPU / ~40 GB CPU; calls ~3–5 min each. **First run in the series to produce a valset-generalizing prompt.** Valset improved monotonically across iterations (0.458 → 0.483 → 0.500 → 0.567), and the final iter-3 candidate beats forensic_v3 by **+0.109 per-item valset rubric points** while simultaneously regressing trainset (−0.090: 0.578 → 0.488). The down-train / up-val pattern is the signature of a prompt that generalizes rather than memorizing — the opposite of run 2. The evolved prompt is half the length of forensic_v3 (894 vs. 1830 chars), drops the numbered-SOP structure entirely, and adds an explicit anti-hallucination directive. Mild critic-to-target leakage: the evolved prompt references "strictly adhering to the events in the log" — gemma3:27b inferred the critic's `expected` field structure and passed it through to the target. Archived at [`wiki/prompts/molmo2-evolved-gemma3-27b-pass3-local.md`](prompts/molmo2-evolved-gemma3-27b-pass3-local.md). Artifact: `raw/gepa-pass3/run_20260411T230738Z.json`.

**Three-run summary:** reflection model choice is the dominant lever on a resource-constrained 4090 setup. llama3:8b can't do the meta-task at all; gpt-oss:20b produces trainset-fitting prompts; **gemma3:27b produces generalization-fitting prompts**. Same target, same critic, same trainset, same seed, same iteration budget — different reflectors give qualitatively different evolution dynamics.

**Headline findings:**
- **Reflection model floor is higher than gpt-oss:20b for this task.** llama3:8b fails the meta-task, gpt-oss:20b produces overfit candidates, gemma3:27b produces generalizing candidates. For the pod-side pass 3, use Gemma 4-31B dense (robust in pass 2, −0.092) as the reflector — not Gemma 4-26B A4B MoE (−0.640 in pass 2, prompt-vulnerable).
- **ADK ⇄ Molmo 2 compat shim is required** for any ADK-based integration: `scripts/adk_molmo_compat.py` → `MolmoFriendlyLiteLlm` collapses ADK's unconditional system message (from `_IdentityLlmRequestProcessor`) into the first user message, works around Molmo 2's Qwen3 chat template rejection of `role="system"`.
- **Text-only critics are gameable and high-variance.** The llama3:8b 5-axis rubric scored hallucinated worked examples higher than real prompts (run 1), and has ~0.17 per-item variance on 3-item valset so even the +0.109 run-3 win is within 1 σ of noise. Pass 3's critic must see the video (multimodal Gemini) or do strict text-fact-checking.
- **4090 is viable for 4B target + CPU-offloaded reflection.** Proven topology: Molmo 2-4B vLLM (`gpu_memory_utilization=0.67`) + one Ollama reflector with CPU partial offload (gpt-oss:20b at ~5.7 GB GPU, OR gemma3:27b at ~6.2 GB GPU) + llama3:8b critic (LRU-evicted between reflection and scoring phases). End-to-end 20–25 min for 3 iterations. Molmo 2-8B target does not fit alongside any meaningful Ollama loop — real pass 3 still needs H100.
- **forensic_v3 is NOT at the rubric ceiling.** Run 2 alone would have suggested it was; run 3 disproves that. A different reflector finds a shorter, anti-hallucination-focused prompt that beats forensic_v3 by a margin larger than the noise floor. The pass-2 "explanation (1) — rubric is the ceiling" reading is weakened: there's real headroom, and the direction of the winning mutation (drop structure, add explicit anti-hallucination) is orthogonal to forensic_v3's design philosophy.
- **Shorter is not worse.** The gemma3:27b-evolved prompt is half forensic_v3's length and wins. Pass 3 pod-side should not enforce minimum-length structure on seed prompts — let evolution explore the length axis.
- **First real positive G1 signal** — but needs (a) re-scoring on the real Gemini 2.5 Pro judge on the full first-pass 20 tasks, (b) transfer to Molmo 2-8B, and (c) a read of Molmo's actual outputs under the evolved prompt to check whether critic-to-target leakage (the "events in the log" phrase) triggers confabulation in practice.

**Wiki updates:**
- `wiki/studies/vlm-computer-use-capability-ceiling.md` → Pass 3 section extended to three runs with per-run tables, three-run comparison matrix, revised lesson list L1-L7 (new L7 "shorter is not worse"), and updated hypothesis state with three pod-side sanity checks.
- `wiki/entities/gepa-adk.md` → Lessons section (L1 floor revised to Gemma 4-31B / gemma3:27b); Open Questions Q4 on seed strategy revised.
- `wiki/index.md` → studies entry rewritten; Prompts section gains the run-3 evolved prompt; Scripts section unchanged.
- **New page**: `wiki/prompts/molmo2-evolved-gemma3-27b-pass3-local.md` → first-class archive of the run-3 evolved prompt with frontmatter metadata, caveats, and a delta table vs. forensic_v3.

**Scripts shipped:** `scripts/adk_molmo_compat.py`, `scripts/run_gepa_molmo_minimal.py`, `scripts/run_gepa_molmo_pass3.py`.

---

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

## [2026-04-10] ingest | Molmo 2 paper + Gemini per-model + HF vs vLLM tech stack

Second primitive batch from parallel research agents. Three concurrent fetches landed (datasets research was canceled when the user added ADK/LiteLLM context to the scope — deferred to next batch).

### Molmo 2 paper (arXiv:2601.10611) — the big findings

Full extraction in `raw/molmo2-paper-arxiv-2601-10611.md`. Summary page at `wiki/sources/molmo2-paper.md`.

**Five findings that reshape everything**:

1. **Molmo 2's video tracking evaluation is natural-scene referring object segmentation** (MeViS, Ref-YT-VOS, Ref-DAVIS, ReasonVOS, Molmo2-Track). **ZERO computer-use / GUI / screen recording coverage.** Any Molmo 2 claim on computer-use video is domain-transfer, not a tested capability. This is the single most important caveat for the planned study.

2. **Gemini naming resolved**: the paper tested against "Gemini 3 Pro" (exact string), which **Vertex AI discontinued on 2026-03-26** and replaced with Gemini 3.1 Pro. These are distinct, sequential models, not aliases. **The Molmo 2 claim is now non-reproducible** because the target model no longer exists on the Vertex AI surface. The study has to pivot from "reproduce Ai2's claim" to "compare Molmo 2 to the current Gemini frontier".

3. **Molmo 2 token budget is now fully known**: 2 FPS default sampling (**double** Gemini/Gemma's 1 FPS default), 128 max frames standard / 384 long-context, **81 vision tokens/frame** (729 SigLIP 2 patches pooled via 3×3 attentional windows), 10,368-31,104 total vision budget, 36,864-65,536 max sequence length.

4. **Exact Gemini 3 Pro comparison numbers** (J&F scores from the paper):
   - Molmo2-Track overall: 56.2 vs 44.6
   - MeViS (valid): 62.3 vs 42.5
   - MeViS (valid-u): 70.8 vs 51.1
   - Ref-YT-VOS (valid): 70.2 vs 55.0
   - Ref-DAVIS (valid): 72.7 vs 66.6 (narrowest gap)
   - ReasonVOS (valid): 65.8 vs 52.6
   - Video pointing: 38.4 vs 20.0 F1

5. **Vision encoder architectural detail beyond "SigLIP 2"**: So400m/14 at 384×384, 380M params, layer 25+19 feature concat (inherited from Molmo 1), 2×2 pooling for image / **3×3 for video**, single-crop video (vs up to 24 crops for image), SwiGLU MLP projection, **bidirectional vision attention (PrefixLM) requires SDPA not FlashAttention-2**. Implications: 384×384 encoder + single-crop video = **small UI text will be unreadable** on HD screen captures.

**Also important**: SlowFast query-driven frame selection in Appendix E — 50% global + 50% local top-scoring frames, matches 224-frame accuracy with ~43% fewer vision tokens. Potentially useful for long computer-use clips where most frames are idle.

### Gemini per-model video specs

Full extraction in `raw/gemini-per-model-video-specs.md`. Updates to `wiki/entities/gemini.md`.

- **Gemini 2.5 Flash (GA)**: 258 tok/frame default, 45-60 min max video, $0.30/1M input, released June 2025, discontinuation not before Oct 2026
- **Gemini 2.5 Pro (GA)**: same video limits, $1.25-$2.50/1M tiered input, 8.4-hour audio cap, community VideoMME ~84.8%
- **Gemini 2.5 Flash-Lite (GA)**: cheapest tier at $0.10/1M, identical video specs to 2.5 Flash
- **Gemini 3 Pro (DISCONTINUED 2026-03-26)**: 70 tok/frame default, Video-MMMU **87.6%** (ranked #1), $2-$4/1M tiered input, explicit audio deprioritization. This is the model Molmo 2 tested against.
- **Gemini 3.1 Pro (preview, Feb 2026)**: same pricing as 3 Pro, 70 tok/frame, community VideoMME ~87.2%, ARC-AGI-2 **77.1%** (2× Gemini 3 Pro's ~38% on reasoning), positioned as "most advanced reasoning Gemini model" not as a video upgrade

**`media_resolution` dial**: on Gemini 3 the enum effectively has only 2 states (70 or 280 tok/frame), not 3. `HIGH` gives 280, everything else gives 70. On Gemini 2.5 the default is 258 and low is 66.

**Pricing math for a 30-clip study**:
- 2.5 Flash-Lite: ~$0.21
- 2.5 Flash: ~$0.30
- 2.5 Pro: ~$1.20
- 3.1 Pro: ~$1.10

Total for running all four: ~$3. Not budget-constrained.

### HF transformers vs vLLM for video

Full extraction in `raw/hf-vllm-video-tech-stack.md`. New concept page at `wiki/concepts/hf-vs-vllm-for-video.md`.

**Critical model-coverage asymmetry**:

- **Molmo 2 video is vLLM-only.** HF transformers has no `model_doc/molmo2.md` on main. vLLM has `Molmo2ForConditionalGeneration` for 4B/8B/O-7B with mode `T + I+ / V` (text+multi-image OR text+video, not mixed).
- **Gemma 4 video works on both.** HF transformers has documented `Gemma4VideoProcessor`. vLLM has `Gemma4ForConditionalGeneration` fully implemented in `gemma4_mm.py` on main (`_VIDEO_MAX_FRAMES=32`, `_VIDEO_MAX_SOFT_TOKENS=70` per frame), but not yet in the published supported-models docs table — **code ships ahead of docs**.

**Decoder backend difference matters**:

- HF transformers uses `torchcodec` (hardware-accelerated, VFR-robust)
- vLLM uses `cv2.VideoCapture` (fragile on VFR; has `--media-io-kwargs '{"video": {"frame_recovery": true}}'` to skip corrupt frames)
- **Computer-use video is often VFR screen capture** — torchcodec is the better choice
- **Decoder-equalization strategy**: decode once with torchcodec, save numpy arrays, feed identical frames to both frameworks. Removes decoder variance from the comparison.

**`--limit-mm-per-prompt` nuance**: the rich JSON form (`{"count": 1, "num_frames": 32, "width": 640, "height": 640}`) only shapes dummy inputs for memory profiling. Does NOT resize at runtime. Runtime frame count comes from the model's HF processor config, not the CLI.

**Pragmatic recommendation for the study**: use **HF transformers for Gemma 4 and Gemini**, **vLLM for Molmo 2** (no HF alternative). Decode once with torchcodec and feed pre-extracted arrays to equalize decoders. Reserve vLLM serving loops for throughput benchmarks or TurboQuant work in the sibling `vllm-kt` project.

### LiteLLM + Google ADK + ADK evaluation framework

User added these to the scope mid-batch. Deferred to next research round. Relevance:

- **LiteLLM** could front all three model families (vLLM-served Molmo 2, vLLM-served Gemma 4, Vertex AI Gemini) with a single `litellm.completion()` API call
- **Google ADK** is the orchestration layer `../molmo-video-analyzer` already uses for agent pipelines
- **ADK evaluation framework** may be the right tool for the study's scoring/comparison, potentially replacing hand-rolled LLM-as-judge code

Research on this + computer-use datasets (the batch that got canceled) is the next ingest round.

### Files created / updated

**New raw files**:
- `raw/molmo2-paper-arxiv-2601-10611.md`
- `raw/gemini-per-model-video-specs.md`
- `raw/hf-vllm-video-tech-stack.md`

**New wiki pages**:
- `wiki/sources/molmo2-paper.md`
- `wiki/concepts/video-tokenization.md`
- `wiki/concepts/hf-vs-vllm-for-video.md`

**Updated wiki pages**:
- `wiki/entities/molmo-2.md` — token budget, vision encoder, exact benchmark numbers, domain mismatch flags
- `wiki/entities/gemini.md` — per-model details, naming resolution, discontinuation warning, pricing math
- `wiki/index.md` — catalogued new entries

### Still pending (deferred to next batch)

- **Computer-use dataset research** (the canceled subagent): OSWorld, UI-Vision, OpenCUA, ScreenAgent, computeruse-data-psai, Screen Content Video
- **ADK + LiteLLM + ADK eval framework research** (added mid-batch)
- **Study methodology page** (`wiki/studies/vlm-computer-use-comparison.md`) — the deliverable itself
- **direnv + GCP runbook** — scaffolded via `.envrc.example`, needs a proper runbook page
- **HF installation runbook** — torchcodec setup for RunPod H100 specifically
- **Wiki correction in sibling vllm-kt** — the existing `vllm-kt/wiki/entities/molmo-2.md` has stale video tracking numbers; flagged in the Molmo 2 paper raw notes. Not a blocker for this kt; address when we next visit vllm-kt.

## [2026-04-10] ingest + methodology | Datasets + LiteLLM/ADK + STUDY METHODOLOGY DRAFT

Third primitive batch (datasets + tech stack) + the study methodology page itself. This is the session where the kt became capable of actually running the comparison.

### Datasets research — computeruse-data-psai is the winner

Six candidates surveyed (full notes in `raw/computer-use-datasets-research.md`, landscape in `wiki/concepts/computer-use-datasets-landscape.md`):

1. **`anaisleila/computer-use-data-psai` ✅** — 3,167 MP4 tasks, MIT license, click events + DOM + reasoning steps as ground truth, per-file downloadable. **The only candidate that ships actual video + task ground truth and has a permissive license.** Primary dataset for the first pass.
2. **AgentNet (OpenCUA) 🔵 runner-up** — richer annotations (pyautogui + CoT per step) but PNG sequences need re-encoding; HF viewer broken. Scale-up path after first pass.
3. **UI-Vision ⚪** — static images only, great for a companion still-image study
4. **OSWorld ❌** — requires running live VMs, not a video corpus
5. **ScreenAgent ❌** — JPG sequences, needs stitching, bilingual noise
6. **Screen Content Video ❌** — video-compression quality dataset, wrong task

**Critical unknown flagged**: psai clip durations are NOT published on the card. Must `ffprobe` 20+ samples before committing — if medians exceed 60s, must segment for Gemma 4's cap. Documented in the entity page and study methodology.

### LiteLLM + Google ADK — transport yes, eval framework no

Full research notes in `raw/litellm-adk-integration.md`. Summary:

- **LiteLLM works cleanly** as a unified `completion()` surface for all three families. Use `vertex_ai/` prefix for Gemini, `hosted_vllm/` prefix for Molmo 2 / Gemma 4. Documented video passthrough for Vertex (via `file` content block with `gs://` URIs) and vLLM (via `video_url` for supported models, or pre-decoded frame sequences as `image_url` for unsupported).
- **LiteLLM's `vertex_ai/` provider is a native Vertex wrapper** — does NOT honor `GOOGLE_GENAI_USE_VERTEXAI=true` env var (that's a google-genai SDK flag).
- **Molmo 2's vLLM registry entry is `T + I+ / V`** — means text+multi-image OR text+video, not mixed. Video path is a separate code branch.
- **Gemini decodes server-side**, open models require client-side pre-decoding — an **unavoidable decoder asymmetry** we document rather than eliminate.
- **Google ADK's LiteLlm wrapper is useful for production agents** but has a known bug ([google/adk-python #4112](https://github.com/google/adk-python/issues/4112)) around `file_data.file_uri` passthrough to LiteLLM vision models — directly blocking for our use case.
- **ADK eval framework is agent-trajectory-centric** — 11 built-in metrics, LLM-as-judge support, but no multi-model comparison CLI, no CSV export, no W&B integration. For raw VLM quality comparison, a ~100-line pandas + LiteLLM harness with a custom judge prompt is cleaner.

**Decision recorded**: use LiteLLM as transport, skip ADK for this study. Keep ADK in scope for downstream production agent work where trajectory evaluation earns its place.

### Study methodology page drafted

**`wiki/studies/vlm-computer-use-comparison.md`** — the actual deliverable. Decisions locked in:

- **Models**: Molmo 2-8B + Gemma 4-26B A4B + Gemma 4-31B dense + Gemini 2.5 Flash + Gemini 3.1 Pro (5 total, skip Molmo 2-4B and Gemini 2.5 Pro for first pass)
- **Dataset**: 20 clips from psai (10 browser + 10 desktop, Easy/Medium difficulty, <60s, DOM snapshots available)
- **Frame sampling**: 1 FPS pinned across all models, up to 32 frames per clip (matches Gemma 4 cap)
- **Prompt**: fixed template for structured task description (app, action sequence, goal, UI elements)
- **Eval**: LLM-as-judge via Gemini 2.5 Pro, 5 axes (action accuracy, goal understanding, UI recognition, temporal grounding, hallucination), 1-5 scale each
- **Harness**: direct pandas + LiteLLM loop, ~100 lines, CSV/parquet outputs
- **Budget**: ~$10-14 total ($3 Gemini API + $8-12 RunPod H100)
- **Timeline**: 3-4 hours wall clock from start of first pass to analysis

**Five methodological caveats documented up front**:
1. Gemini 3 Pro claim is non-reproducible (discontinued)
2. Molmo 2 never trained on computer-use video — pure domain transfer
3. Vision encoder resolution limits (384² for Molmo 2, downscaled frames for Gemma 4, variable for Gemini)
4. Default frame rates differ (Molmo 2 is 2 FPS, others 1 FPS; we pin to 1 FPS for fairness)
5. Decoder backend asymmetry between Gemini (server-side) and open models (client-side)

### Files created

**Raw**:
- `raw/computer-use-datasets-research.md`
- `raw/litellm-adk-integration.md`

**Wiki entities**:
- `wiki/entities/computeruse-data-psai.md`
- `wiki/entities/litellm.md`
- `wiki/entities/google-adk.md`

**Wiki concepts**:
- `wiki/concepts/computer-use-datasets-landscape.md`

**Wiki studies**:
- `wiki/studies/vlm-computer-use-comparison.md` — **THE DELIVERABLE SKELETON**

**Updated**:
- `wiki/index.md` — added Studies section with the main study, grouped Entities into Models/Datasets/Tools
- `wiki/log.md` — this entry

### Still pending before the first pass runs

Runbooks (all needed before execution):
- [ ] `runbooks/direnv-gcp-setup.md` — direnv + `gcloud auth application-default login` + `VERTEXAI_PROJECT/LOCATION` env vars
- [ ] `runbooks/dataset-sampling.md` — the 8-step psai selection procedure with real field names and ffprobe check
- [ ] `runbooks/vllm-serving-molmo2-gemma4.md` — vLLM server commands for 3 open models (Molmo 2-8B, Gemma 4-26B, Gemma 4-31B) with the right `--limit-mm-per-prompt` / `--media-io-kwargs` flags
- [ ] `runbooks/harness-execution.md` — how to run the pandas + LiteLLM loop + judge scoring + analysis

Once those land and a psai manifest is frozen, the first pass can execute.

## [2026-04-10] runbooks | Execution layer drafted (00-07) + schema.py

Implementation layer. **Machine interrogation** revealed the laptop is a ridiculously capable dev station (RTX 4090 24 GB, Ryzen 7 7800X3D, 124 GB RAM, 252 GB HF cache with Molmo 2-8B, Gemma 4-26B A4B, Gemma 4-26B AWQ, and psai dataset all pre-cached). This is what I should have checked before writing the first draft of runbooks assuming a pure-RunPod execution model.

**The laptop changes execution strategy**:
- Molmo 2-8B fits on 4090 BF16 (~16 GB)
- Gemma 4-26B A4B AWQ fits on 4090 (~15 GB, already cached via `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`)
- Gemma 4-31B dense does NOT fit (61 GB BF16, borderline even at 4-bit)
- Gemini is API-only regardless

**Revised execution plan**: hybrid laptop-first — run Molmo 2, Gemma 4-26B, and both Gemini models locally + via Vertex AI (free compute), use RunPod **only for Gemma 4-31B** (~1 hour H100). Cuts total cost from ~$17 → ~$11. Alternatively go all-RunPod for reproducibility at ~$17.

### Runbooks written (eight total)

1. **`00-runbook-order.md`** — updated with laptop-first branch in the flow diagram + three cost strategies (laptop-first, laptop-smoke+pod-full, all-pod)
2. **`01-direnv-gcp-setup.md`** — laptop-side auth: `gcloud auth application-default login`, direnv `.envrc` with HF_TOKEN + VERTEXAI_PROJECT, smoke tests for Gemini and HF access
3. **`02-runpod-pod-bootstrap.md`** — RunPod H100 setup with `uv venv .venv-mvakt --python 3.12` (not system pip), package install, model pre-warming, Vertex AI ADC copy or re-auth, tmux session
4. **`02a-laptop-dev-alternative.md`** — RTX 4090 path: uv venv at kt root, KDE VRAM tradeoffs (option A: tty+isolate, option B: keep KDE, option C: close apps), existing HF cache check, hybrid execution plans
5. **`03-dataset-sampling.md`** — psai 8-step sampling (inspect schema → filter → sample → download → ffprobe → segment if needed → verify → commit manifest). Placeholder field names flagged for inspection-first.
6. **`04-vllm-serving.md`** — 3 vllm serve commands (Molmo 2-8B port 8000, Gemma 4-26B A4B port 8001, Gemma 4-31B port 8002) with `--structured-outputs-config.backend xgrammar`, `--limit-mm-per-prompt`, `--media-io-kwargs frame_recovery` for VFR screen captures, text-only schema sanity check before committing to the multimodal+structured combo
7. **`05-smoke-test.md`** — 2×2×3 matrix runner (5 clips × 3 models × 2 output formats × 2 schema orderings = 60 inference + 60 judge calls), complete `scripts/smoke_test.py` inline, go/no-go criteria (schema compliance ≥95%, format tax ≤5pp, ordering delta >3pp)
8. **`06-harness-execution.md`** — full 100-call harness with laptop Phase A / RunPod Phase B / merge Phase C, complete `scripts/harness.py` inline, phase flags (`--phase laptop | runpod-31b-only | all`)
9. **`07-judge-scoring.md`** — primary (Gemini 2.5 Pro, T=0.7, 3 samples, mean agg) + secondary (GPT-4o on 20% subset), self-preference check for Gemini targets, complete `scripts/judge_scoring.py` inline with `JudgeScores` Pydantic class

### Code artifacts

- **`scripts/schema.py`** — Pydantic `VideoAnalysis` (reasoning-first, default) + `VideoAnalysisAnswerFirst` (answer-first, smoke test variant) + `parse_freeform_to_video_analysis()` regex fallback. **Action.value is flattened to `value_text` + `value_scroll` + `value_number`** instead of `Optional[object]` per the [Pydantic compatibility concept](concepts/pydantic-schema-cross-engine-compatibility.md) — avoids the anyOf-with-null landmine.

### Key implementation decisions

- **`uv venv --python 3.12`** chosen over system python (Bazzite 43 has Python 3.14.3 which is too new for some wheels, and PEP 668 blocks `pip install` on immutable OS anyway)
- **`--structured-outputs-config.backend xgrammar`** as the default vLLM backend (fallback: outlines)
- **Gemini gets native video via `Part.from_uri` or inline base64**, vLLM models get pre-decoded frames via torchcodec (decoder asymmetry documented in the [HF vs vLLM concept](concepts/hf-vs-vllm-for-video.md))
- **Reasoning-first schema ordering** as the default, answer-first only in the smoke test's ordering variant
- **Judge temperature 0.7, 3 samples, mean aggregation** per the literature (arXiv:2506.13639)
- **Secondary judge non-negotiable** on 20% subset — Gemini judging Gemini targets needs bias detection
- **`--phase` flag** on `harness.py` so laptop and RunPod runs can be split cleanly and merged afterward

### Machine interrogation findings (for the record)

```
Hardware: Bazzite 43 Kinoite, Fedora 43 base
  GPU: NVIDIA GeForce RTX 4090 24 GB (driver 595, CUDA 13.2)
  CPU: Ryzen 7 7800X3D (8c/16t)
  RAM: 124 GB (48 GB used, 76 GB available)
  Disk: 930 GB (827 GB used, 96 GB free — tight)

System python: 3.14.3 (too new for vllm wheels — use uv venv)
Pre-installed: torch 2.11.0+cu130, transformers 4.57.6, pydantic 2.12.5
CLI tools: direnv, gcloud, uv, ffmpeg, tmux, gh, jq, git — all present

HF cache: 252 GB at ~/.cache/huggingface/, includes:
  - datasets--anaisleila--computer-use-data-psai  ← already cached!
  - models--allenai--Molmo2-8B                     ← already cached!
  - models--allenai--Molmo2-4B
  - models--google--gemma-4-26B-A4B-it             ← already cached! (BF16)
  - models--cyankiwi--gemma-4-26B-A4B-it-AWQ-4bit  ← already cached! (fits 4090)
  - models--google--gemma-4-E2B-it
  - (plus Gemma 2/3 family, Molmo 7B-D)
  NOT cached: google/gemma-4-31B-it (the only one we need to download)

Sibling projects in ~/Projects: molmo-video-analyzer (has computer-use data dir +
  experiments exp-030/031/032), turboquant-vllm, vllm, vllm-kt, gepa-adk, etc.
```

**Verdict**: this machine could run ~80% of the study without RunPod at all. RunPod is needed only for Gemma 4-31B dense. This is the basis for the laptop-first execution plan.

### Files created

**Runbooks** (8 pages): `00-runbook-order.md`, `01-direnv-gcp-setup.md`, `02-runpod-pod-bootstrap.md`, `02a-laptop-dev-alternative.md`, `03-dataset-sampling.md`, `04-vllm-serving.md`, `05-smoke-test.md`, `06-harness-execution.md`, `07-judge-scoring.md`

**Scripts** (1 file committed, 3 more to be created on first run): `scripts/schema.py`. The smoke_test.py / harness.py / judge_scoring.py scripts are specified inline in their respective runbooks and get created when the runbook is first executed.

### Index updates

- `wiki/index.md` — Runbooks section populated with all 8 runbook links + Scripts section listing the code files

### Still pending

**Nothing pending for the kt itself.** The research + methodology + runbook layers are all complete. Remaining work is **execution**:

1. Actually run the 8-runbook sequence and collect data
2. Fill in the `## Results` and `## Findings` sections of the study page
3. Maybe write the TQ video quality impact follow-up study (runbooks for that are still a stub)
4. Update the `molmo-video-analyzer` project with the findings and merge back

## [2026-04-10] ingest | Structured output quality literature + Pydantic compatibility

Sixth research batch. Targeted at tier-2 primitives that were flagged but not load-bearing in earlier batches. Agent tool hung on two of three launches — completed with targeted fetches + knowledge-based synthesis for the missing pieces.

### What completed

- **Structured output quality literature** (agent returned with rich content). Full notes in `raw/structured-output-quality-literature.md`. Concept page at `wiki/concepts/structured-output-quality.md`.

### What didn't complete (agent hung)

- **Frame selection strategies** — deferred. Our 32-frame/1-FPS regime is well under all model caps, uniform sampling is the documented baseline everyone starts with, and Molmo 2's SlowFast (Appendix E) is our only real lead. Revisit if the first-pass results suggest frame starvation.
- **Pydantic schema cross-engine compatibility** — replaced with a knowledge-based concept page (`wiki/concepts/pydantic-schema-cross-engine-compatibility.md`) from documented feature matrices I already had in the wiki plus general JSON Schema tooling knowledge. Flagged all untested items explicitly.

### Key findings from the structured output quality literature

**Four canonical papers**:

1. **Tam et al 2024** (arXiv:2408.02442, EMNLP 2024) — canonical "structured hurts" claim. Headline: Claude-3-Haiku GSM8K **86.5% → 23.4% (-63pp)** under JSON mode. But classification goes the other way: Gemini-1.5-Flash DDXPlus **41.6% → 60.4% (+19pp)**.
2. **dottxt rebuttal** (blog.dottxt.ai/say-what-you-mean.html, 2024) — methodology critique showing the Tam results are prompt-mismatch artifacts. Replicated Llama-3-8B: **structured matches or exceeds free-form** on GSM8K, Last Letter, Shuffle Object when prompts are matched and schemas are included.
3. **Geng et al JSONSchemaBench** (arXiv:2501.10868, ICLR 2025) — Guidance token-healing produces **small positive deltas** on reasoning tasks. "Constrained decoding does not inherently degrade quality."
4. **"The Format Tax"** (arXiv:2604.03616, 2026) — most comprehensive: open-weight models show 5-15pp drops on reasoning tasks, **frontier API models (Claude 4.5 Haiku, GPT-5.4-nano, Grok-4.1) show near-zero deltas**. Decomposes format tax into prompt-cost vs mask-cost; prompt cost dominates.

**The single biggest mitigation across all papers**: **reasoning-first field ordering**. Putting `description`/`intent`/`reasoning` fields BEFORE `action`/`answer` fields in the schema alone explains most of the published variance. The model generates field-by-field in schema order; answer-first forces commit-before-think.

**VLM / video-VLM evidence: ZERO published work.** The proposed smoke test would produce the first direct free-form vs structured comparison for Molmo 2 and Gemma 4 on video, and the most rigorous test of Gemini's self-warning on video input specifically.

**Expected priors for the smoke test** (from text-LLM literature):

| Model | Expected format-tax delta |
|---|---:|
| Gemini 2.5 Flash / 3.1 Pro | ~0pp on extraction, ~3pp on reasoning |
| Gemma 4-26B A4B MoE | 3-8pp on reasoning axes |
| Gemma 4-31B dense | 3-10pp on reasoning axes |
| Molmo 2-8B | 5-15pp on reasoning axes (Qwen3-8B backbone aligns with Format Tax's qwen3-8b findings) |

If measured deltas exceed these priors, suspect prompt mismatch or ordering issues, not a fundamental VLM finding.

### Study methodology revision (third time lucky)

The smoke test becomes a **2×2×3 matrix** instead of 2×3:

- 5 clips × 3 models × 2 output formats × **2 schema orderings** = **60 calls**
- Free-form + reasoning-first baseline
- Free-form + answer-first baseline
- Structured + reasoning-first (current plan)
- Structured + answer-first (ordering stress test)

**Why**: isolates format-tax from ordering-tax so we don't conflate the two. Prior to this research, rejecting structured output because of poor ordering would have been the wrong conclusion.

**Deterministic parsing** for free-form baselines (regex, not LLM-judge) — dottxt showed 4+pp difference on parser choice alone.

### Pydantic compatibility findings

**From knowledge, not a subagent** — flagged as such in the concept page.

**The landmine in our current schema**: `Action.value: Optional[object]`. Pydantic v2 emits `{"anyOf": [{"type": "object"}, {"type": "null"}]}` for this, which Gemini docs explicitly flag as "limited support — can trigger InvalidArgument: 400". Recommended mitigation: flatten to explicit per-type fields (`value_text`, `value_scroll`, etc.).

**Other known issues**:
- `tuple[int, int]` produces `prefixItems` (newer JSON Schema draft, not universally supported) — use `List[int]` with `min_items=2, max_items=2` instead
- Optional fields conflict with OpenAI strict mode (irrelevant for our Vertex/vLLM plan)
- Recursive models break most engines (we don't have any)

**Everything else is green**: `Literal` enums, nested `BaseModel`, `List[X]`, basic types, descriptions on fields (Gemini uses them as generation hints).

### Files created

- `raw/structured-output-quality-literature.md`
- `wiki/concepts/structured-output-quality.md`
- `wiki/concepts/pydantic-schema-cross-engine-compatibility.md`

### Files updated

- `wiki/studies/vlm-computer-use-comparison.md` — smoke test revised to 2×2×3 matrix, novel-contribution framing added
- `wiki/index.md` — two new concept pages added
- `wiki/log.md` — this entry

### Deferred

- **Frame selection strategies** — our regime doesn't need it, uniform is the documented baseline, SlowFast is the known fallback. Revisit post-first-pass if there's evidence of frame starvation.
- **Guided decoding + multimodal literature** — specifically whether xgrammar/outlines/guidance papers discuss VLMs. The Format Tax paper is close but text-only. Deferred as a runbook-era concern — we'll find out whether it works when we run the smoke test.

## [2026-04-10] lint | Second pass — cross-reference structured output + schemas

Quick lint after the structured-output batch. Found that four entity pages (LiteLLM, Molmo 2, Gemma 4, Gemini) had no Connections entries pointing at the new `structured-output-for-vlm-video.md` and `video-to-action-schemas.md` concept pages. Fixed all four with one-line cross-links that also flag the per-entity nuance:

- LiteLLM: entry point for schema enforcement across both Vertex and `hosted_vllm/`
- Molmo 2: open question whether vLLM xgrammar handles Molmo 2 multimodal + schema (undocumented)
- Gemma 4: same open question on both vLLM and HF transformers paths
- Gemini: native `response_json_schema` support, most mature surface, with the docs' quality-decrease caveat

No other issues found. Index.md is complete (all 8 concepts, all 6 entities, all 2 studies, all 5 sources catalogued). Historical "naming ambiguity" references in the log are expected artifacts of earlier batch documentation and correctly remain as historical record. VideoGUI eval-code TODO references point at upstream's repo TODOs, not ours. `psai` parquet field names remain a legitimate open question.

## [2026-04-10] ingest | Structured output + video schemas

Fifth research batch. Launched 2 parallel agents after the LLM-as-judge + eval benchmarks + SigLIP 2 ingest. Agent 1 (structured output mechanisms) hung mid-task and was re-run as targeted WebFetches. Agent 2 (schemas survey) returned successfully with strong content.

### Structured output mechanisms

Fetched directly (bypassing subagent) from Vertex AI docs, AI Studio docs, LiteLLM json_mode docs, and vLLM structured outputs doc. Full notes in `raw/structured-output-mechanisms.md`. Concept page at `wiki/concepts/structured-output-for-vlm-video.md`.

**Mechanism matrix**:

| Surface | API | Pydantic | Video+schema docs? |
|---|---|:---:|:---:|
| Gemini Vertex AI | `response_mime_type="application/json"` + `response_json_schema=...` | ✓ via `.model_json_schema()` | **Not documented**, expected to work |
| LiteLLM unified | `response_format={"type": "json_schema", ...}` or Pydantic class directly | ✓ directly | **Not documented**, orthogonal to messages |
| vLLM `hosted_vllm/` | `--structured-outputs-config.backend xgrammar` + OpenAI-standard `response_format` | ✓ via beta client | **Zero VLM-specific guidance** — untested |

**Critical gaps flagged**:

1. **vLLM + multimodal + structured output is an open question.** No documentation, no VLM-specific warnings, no published examples. This is the biggest technical risk in the study's structured-output strategy. Smoke test required.
2. **Gemini docs warn** *"Using structured output on tuned Gemini models can result in decreased model quality"* — direct quote, no magnitude given. Worth empirical measurement.
3. **Nobody publishes quality comparisons** of free-form vs JSON-schema-constrained output on VLMs, let alone on video-VLMs specifically. The study's smoke test could produce the first such data point in the ecosystem.
4. **LiteLLM's provider matrix** lists Vertex AI but NOT `hosted_vllm/` for `json_schema` support. Expected to work via OpenAI-compat pass-through but not officially tested.

### Video-to-action schemas survey

Full notes in `raw/video-action-schemas-research.md`. Concept page at `wiki/concepts/video-to-action-schemas.md`.

**14 schemas surveyed** across three output types (action trajectories, NL transcripts with timestamps, SOP/procedure documentation):

**Action schemas**: Mind2Web, Browser-Use, BrowserGym/WorkArena, Playwright-MCP, Claude Computer Use, WebArena DSL, pyautogui, SeeClick/ShowUI, AITW/AndroidWorld.

**Transcript schemas**: WebVTT/SRT, Whisper JSON, Gemini native `MM:SS` strings, ARGUS sentence-level.

**SOP schemas**: BPMN, Step Functions, LangGraph/CrewAI, OpenAI function-calling, commercial video-to-SOP tools, VideoGUI hierarchical.

**Convergence finding**: trajectory schemas all converge on `{action_type, target, value}` where target is a coordinate, element index/ref/bid, or DOM/a11y selector. None of them have native timestamps — they assume step-wise evaluation against static screenshots or live environments, not video.

**The proposed unified schema**: 5 top-level fields (`video_id`, `video_duration`, `overall_goal`, `environment`, `steps[]`) + 10 per-step fields (`id`, `start`, `end`, `description`, `intent`, `action.{type, target, value}`, `observed_state`, `expected_outcome`) + 14-verb controlled action vocabulary + Gemini-native `MM:SS` timestamp strings.

**Downstream compatibility**:

| Downstream consumer | Fields needed | Schema covers? |
|---|---|:---:|
| Playwright pseudo-code synthesis | action verb + element descriptor + value | ✓ (via `label` → `getByText`/`getByRole`) |
| NL transcript index | sentences + timestamps | ✓ (flatten to `[{start, end, text: description}]`) |
| SOP / agent builder | ordered steps + intents + preconditions + postconditions | ✓ (via `observed_state` / `expected_outcome`) |
| Playwright-MCP | element-by-label grounding | ✓ (`action.target.label`) |
| Mind2Web | action verb + operation | ✓ (subset) |
| ARGUS evaluation | sentence-segmented descriptions | ✓ (via `steps[].description`) |
| Whisper/VTT | start/end/text | ✓ (trivial projection) |

**User's existing downstream tooling** (Playwright pseudo-code extractors, NL transcript generators with timestamps, SOP synthesis pipelines) all consume strict subsets of this schema without the study coupling to any specific pipeline. **Design constraint satisfied**: compatible but not overfit.

### Major study methodology revision

The study prompt and output format are now **structured JSON via `response_format`** rather than free-form text. Key additions:

- **Pre-flight smoke test** (5 clips, free-form vs structured, measures schema compliance + quality delta + vLLM multimodal-schema compatibility) — added as a mandatory step before the full run
- **Fallback hierarchy** documented: try different vLLM backend → post-hoc extraction via second LiteLLM call → asymmetric structured/free-form comparison
- **Prompt rewritten** with one-shot example of the unified schema (Chrome search for "hello world" — 3 steps, shows all required fields)
- **Pydantic `VideoAnalysis` class** specified; passed via LiteLLM `response_format` for all three families

### Files created / updated

**New raw files**:
- `raw/structured-output-mechanisms.md`
- `raw/video-action-schemas-research.md`

**New wiki concept pages**:
- `wiki/concepts/structured-output-for-vlm-video.md`
- `wiki/concepts/video-to-action-schemas.md`

**Updated**:
- `wiki/studies/vlm-computer-use-comparison.md` — **structured output strategy + smoke test + one-shot-example prompt + fallback plan**
- `wiki/index.md` — added two new concept pages

### Still pending for first run

Same runbooks as before, plus:
- [ ] Pilot implementation of the unified schema as a Pydantic class + one-shot prompt template file
- [ ] Smoke test runbook (5 clips × 3 models × 2 output formats × scoring = 30 calls, pre-flight before the main 100-call run)
- [ ] Post-hoc extraction fallback script (only needed if structured output fails the smoke test)

## [2026-04-10] ingest | LLM-as-judge + eval benchmarks + SigLIP 2

Three parallel research agents after the lint pass identified primitive gaps. All landed. Findings materially reshape the study's evaluation methodology.

### LLM-as-judge methodology

Full notes in `raw/llm-as-judge-research.md`. Concept page at `wiki/concepts/llm-as-judge.md`.

**Key literature ingested**:

- **Zheng et al 2023** ([arXiv:2306.05685](https://arxiv.org/abs/2306.05685)) — canonical paper, identifies baseline bias taxonomy (position, verbosity, self-enhancement)
- **G-Eval** ([arXiv:2303.16634](https://arxiv.org/abs/2303.16634)) — auto-CoT + structured output pattern, ~85% human alignment
- **Li et al 2024 survey** ([arXiv:2411.15594](https://arxiv.org/abs/2411.15594))
- **Wataoka et al 2024** ([arXiv:2410.21819](https://arxiv.org/abs/2410.21819)) — **self-preference is a perplexity effect, not identity recognition. Transfers across same-family models.** Critical for our Gemini-judges-Gemini setup.
- **CALM** ([llm-judge-bias.github.io](https://llm-judge-bias.github.io/)) — 12-bias taxonomy. Gemini NOT evaluated.
- **arXiv:2506.13639 2025** — empirical design choices. **Sampling beats greedy** (GPT-4o 0.635 → 0.666 Pearson at T=1.0). **Mean > median > majority vote** for aggregation. CoT has minimal benefit when rubric is clear. **Reference answers are the biggest calibration lever** — ~10-point correlation drop without them.
- **Chen et al 2503.05977** (ICLR 2025) — **only GPT-4o validated as a reliable video judge**. Gemini as video judge is essentially unstudied in peer-reviewed literature.

**Decisions locked in for the study**:

- **Primary judge**: Gemini 2.5 Pro at **T=0.7** (not 0), 3 samples with mean aggregation, JSON structured output, no CoT, no few-shot
- **Secondary judge on ≥20% subset**: GPT-4o or Claude 4 Sonnet. **Non-negotiable** given self-preference risk. Reports Spearman ρ per axis, flags any >0.3 point gap on Gemini-family outputs.
- **Reference answers**: dense sentence-level golden captions per clip (manual for 5 pilot clips + synthetic from psai reasoning steps for remaining 15, compare delta)

### Computer-use evaluation benchmarks

Full notes in `raw/computer-use-eval-benchmarks-research.md`. Concept page at `wiki/concepts/computer-use-evaluation-benchmarks.md`.

**14 benchmarks surveyed**. Three deserve ingestion and borrowing:

- **⭐ GUI-World** ([arXiv:2406.10819](https://arxiv.org/abs/2406.10819), ICLR 2025) — **the closest published analog to our study**. 12,000+ GUI videos, Detailed + Summarized Captioning subtasks, LLM-judge 1-5 scoring against published golden answers. Video-native, GUI-specific.
- **⭐ ARGUS** (Rawal et al, ICCV 2025) — dense video captioning eval. Not GUI-specific but the methodology is the most rigorous published: **ArgusCost-H** (hallucination via NLI), **ArgusCost-O** (omission — what the model missed), **DP-based temporal ordering penalty**. **91.26% human agreement.**
- **⭐ VideoGUI** (NeurIPS 2024) — hierarchical eval: high-level planning / mid-level narration / atomic execution. Maps cleanly onto our axes with better structure.

Other surveyed: ScreenSpot, SeeClick, Mind2Web, WebArena, VisualWebArena, OSWorld, UI-Vision, ScreenAgent, WebVoyager, AndroidWorld/AITW, WindowsAgentArena, CRAB. Mostly disqualified as primary (wrong task shape or execution-based, not perception).

**Major study methodology revision**: the ad-hoc 5-axis rubric has been replaced with a structure that adopts VideoGUI's hierarchical decomposition, ARGUS's hallucination + omission + temporal-ordering scoring, and GUI-World's golden-answer similarity as a sanity check. **Two independent scoring paths run in parallel**: ARGUS (rigorous) + GUI-World-style Likert (simpler), then correlate to validate.

**Critical new axis added**: **Omission** (ArgusCost-O) — our original rubric didn't measure "what the model missed", only "what it got wrong". ARGUS separates these cleanly.

### SigLIP 2

Full notes in `raw/siglip2-research.md`. Entity page at `wiki/entities/siglip2.md`.

**Key findings**:

- **Paper**: Tschannen et al, [arXiv:2502.14786](https://arxiv.org/abs/2502.14786), Google DeepMind, Feb 2025
- **Architecture**: So400m/14 at 384², 400M params, 27 layers, 27×27 = 729 patches per image
- **Training objective**: four losses combined — sigmoid contrastive + LocCa decoder/captioning + self-distillation (final 20%) + online data curation
- **Training data**: WebLI (90% English web image-text pairs). **No UI / screen-capture / document augmentation disclosed.**
- **LocCa gives incidental OCR capability** but doesn't specifically train on UI
- **Benchmark data**: TextVQA 74.0, DocVQA 65.9 (weak), **InfoVQA 37.1 (very weak)** under PaliGemma eval
- **Variants available**: 224, 256, 384, 512 resolutions. **`siglip2-so400m-patch16-512` and NaFlex variants exist** and are explicitly pitched in the HF blog for "OCR tasks" and "document understanding"
- **Molmo 2 chose 384² anyway** — no paper justification, likely for Molmo 1 compat. Leaving capability on the table for UI content specifically.

**Critical correction to earlier study claim**:

Previous study draft asserted "Molmo 2's 384² encoder will make small UI text unreadable". **This is OUR inference, not a cited fact.** The SigLIP 2 paper has no limitations section discussing text legibility. The claim is now framed as an **extrapolation** grounded in:

1. Pixel arithmetic (1920×1080 → 384² = ~25× fewer pixels, 12pt UI text ~16px → ~3px)
2. Training data absence of UI content
3. Weak absolute InfoVQA 37.1 / DocVQA 65.9 scores as indirect evidence
4. Molmo 2's single-crop-per-video-frame pipeline that bypasses the K=24 image multi-crop compensation

**Explicitly flagged as extrapolation** in both the Molmo 2 entity page and the study methodology caveat.

### Files created / updated

**New raw files**:
- `raw/llm-as-judge-research.md`
- `raw/computer-use-eval-benchmarks-research.md`
- `raw/siglip2-research.md`

**New wiki pages**:
- `wiki/entities/siglip2.md`
- `wiki/concepts/llm-as-judge.md`
- `wiki/concepts/computer-use-evaluation-benchmarks.md`

**Updated**:
- `wiki/entities/molmo-2.md` — SigLIP 2 cross-link, "unreadable UI text" claim reframed as extrapolation with supporting evidence chain
- `wiki/studies/vlm-computer-use-comparison.md` — **major evaluation methodology revision**: temperature 0 → 0.7, 1 sample → 3 samples with mean aggregation, no secondary judge → mandatory secondary judge on 20% subset, flat 5-axis rubric → VideoGUI hierarchical structure with ARGUS scoring inside, added omission axis, added GUI-World similarity sanity check, dense sentence-level golden answers instead of raw reasoning steps as reference
- `wiki/index.md` — added vision-encoder subsection, new concept pages under Concepts

### Still pending

No new runbook work. The methodology is now ready for runbook writing and first study execution. Pending runbook pages unchanged:

- [ ] `runbooks/direnv-gcp-setup.md`
- [ ] `runbooks/dataset-sampling.md`
- [ ] `runbooks/vllm-serving-molmo2-gemma4.md`
- [ ] `runbooks/harness-execution.md`
- [ ] `runbooks/judge-scoring.md` (new, implied by the methodology revision)

## [2026-04-10] lint | Cross-reference pass + stale-claim sweep

First health check after three ingest batches. Ran it before writing runbooks so the primitives are clean before any execution-layer work.

### Files checked

17 wiki content pages (3 studies/concepts/sources dirs) + index + log + overview. Used ripgrep for link extraction, frontmatter checks, and stale-marker detection.

### What was found

**Stale claims (4 instances)** — statements that were true when written but have since been superseded by newer ingests:

1. `sources/gemini-video-api-docs.md:110` — "naming ambiguity to resolve" for Gemini 3 Pro. **Resolved in the second batch** (paper and Vertex docs confirmed 3 Pro and 3.1 Pro are distinct, and 3 Pro was discontinued 2026-03-26). Updated to point at the Gemini entity's resolution section.
2. `sources/molmo2-blog.md` — had a full "Naming ambiguity to resolve" section listing three hypotheses. Rewritten as "Naming — RESOLVED" section with the actual outcome (they're distinct, 3 Pro discontinued, study pivots from reproduction to current-frontier comparison).
3. Multiple "(pending)" markers next to links to concept/study pages that now exist: `entities/molmo-2.md`, `entities/gemma-4.md`, `entities/gemini.md`, `concepts/video-tokenization.md`, `concepts/hf-vs-vllm-for-video.md`, `sources/molmo2-paper.md`, `sources/molmo2-blog.md`. All replaced with substantive one-line descriptions of the target page's current content.
4. `entities/computeruse-data-psai.md` — inline "TBD" marker for parquet field names. Rephrased as a proper open-question reference. Legitimate unknown retained in the Open Questions section.

**Missing cross-references (5 entity pages)** — pages whose Connections sections were thin. Restructured all entity Connections into subsections (Sources / Related entities / Concepts / Studies / Runbooks) and filled in missing cross-links:

- `entities/molmo-2.md` — added link to Molmo 2 paper source (was only in frontmatter), added LiteLLM entity cross-link (previously missing), added HF vs vLLM concept cross-link (calls out that Molmo 2 video is vLLM-only)
- `entities/gemma-4.md` — added HF vs vLLM concept cross-link (calls out the Gemma 4 video-in-code-not-docs status), added LiteLLM entity cross-link, added note about `gemma4_mm.py` in the concept connection
- `entities/gemini.md` — added HF vs vLLM concept cross-link (server-side decoder asymmetry), added LiteLLM entity cross-link, added Video tokenization cross-link (media_resolution dial details)
- `entities/litellm.md` — added explicit cross-links to all three model families (Molmo 2, Gemma 4, Gemini) in Connections section; they were referenced in the body but not in the list
- `entities/google-adk.md` — added cross-links to LiteLLM, Molmo 2, Gemma 4, Gemini in Connections; added explicit "External references" subsection for the downstream molmo-video-analyzer project

**Frontmatter check**: all 17 wiki content pages have consistent `title`, `type`, `tags`, `created`, `updated` fields. Source pages have appropriate `source_type`, `authors`, `date`, `url`/`urls`, `raw` fields. Minor cosmetic variation (`url` vs `urls` — one source has two URLs so uses a list) is acceptable and not worth normalizing.

**Orphan check**: no orphans. All wiki pages have inbound links from either the index, the study methodology, or multiple other pages.

**Contradiction check**: three potential contradictions resolved by clarification rather than change:
- `molmo-2.md` says "4B is the RTX 4090 sweet spot"; study picks 8B. Not contradictory — study uses H100 for the larger models, and the study page explains why 4B is skipped for the first pass (nearly identical benchmark scores, not worth the extra runs). Kept as-is.
- `gemini.md` treats 2.5 Pro as a primary target in the pricing table; study skips 2.5 Pro as a tested model BUT uses it as the judge. The two roles (target vs judge) are distinct. The study page already calls this out in the LLM-as-judge section. Not a contradiction.
- Molmo 2 token cost per frame: consistent at ~81 across all pages after the second-batch paper update. No action needed.

**Remaining legitimate `(pending)` markers** (kept as-is): three references to runbook pages that genuinely don't exist yet (`runbooks/direnv-gcp-setup.md`). Will clear when the runbook batch lands.

### Concepts flagged as "important but lacking a page"

Per the lint workflow in CLAUDE.md, noting these for potential future expansion (not blockers):

1. **LLM-as-judge methodology** — heavily used in the study page, no standalone concept page. Could become `concepts/llm-as-judge.md` if the study expands to multiple judging strategies or if LLM-as-judge becomes a cross-study methodology.
2. **SigLIP 2** — referenced as Molmo 2's vision encoder; could become an entity page if we track multiple VLMs using it.
3. **Decoder equalization strategy** — referenced in the hf-vs-vllm concept, could become a standalone concept if the study's decoder asymmetry becomes a broader methodology point.

None of these are blockers for the first study pass. Adding them would be "expansion work" rather than "fix the wiki" work.

### Data gaps flagged (genuine unknowns, not bugs)

1. **psai clip duration distribution** — not published on the dataset card. Must `ffprobe` ~50 random samples before committing to the 20-clip manifest. Documented in `entities/computeruse-data-psai.md` Open Questions.
2. **psai parquet schema field names** — the access-pattern code in the entity page uses placeholder field names (`difficulty`, `dom_available`, `is_duplicate`, `video_path`). Real names TBD until schema inspection.
3. **Gemini 3 Pro archival endpoint** — discontinued 2026-03-26 but unclear whether Google retains an archival endpoint for reproducibility. Probably none, but worth verifying before claiming "non-reproducible" as a final statement.
4. **`hosted_vllm/` URI scheme support** — LiteLLM's `file` content block with `https://` URIs vs `gs://` only — affects whether the study needs GCS upload in the loop. Documented in `entities/litellm.md` Open Questions.

### Files modified

- `wiki/sources/gemini-video-api-docs.md` — naming ambiguity note rewritten
- `wiki/sources/molmo2-blog.md` — full "Naming — RESOLVED" section replaces the open-question section
- `wiki/sources/molmo2-paper.md` — "(pending)" markers removed, replaced with current-state descriptions
- `wiki/entities/molmo-2.md` — Connections restructured into subsections, cross-links added
- `wiki/entities/gemma-4.md` — same
- `wiki/entities/gemini.md` — same
- `wiki/entities/litellm.md` — same
- `wiki/entities/google-adk.md` — same
- `wiki/entities/computeruse-data-psai.md` — TBD inline marker rephrased as open question
- `wiki/concepts/video-tokenization.md` — stale "(pending)" removed
- `wiki/concepts/hf-vs-vllm-for-video.md` — same

### State of the wiki after the lint

- 17 content pages + index + log + overview
- 8 raw files
- Zero stale "pending" claims about existing pages
- Zero broken internal links (runbook links are documented as genuinely pending)
- Zero contradictions
- All entity pages have structured Connections with Sources / Related entities / Concepts / Studies subsections
- Ready for runbook writing + first study pass execution

## [2026-04-10 evening] First pod execution — runbook 02/03/04 + sibling ingest

**RunPod H100 pod bootstrap + runbook 02 first execution** (commit `990aee6`)

Executed runbook 02 end-to-end on a fresh RunPod H100. Hit 8 distinct papercuts, all captured in that runbook's discoveries log:

- `/proc/1/environ` dump needed `sed` prefix to add `export` before each line, else child processes ignored HF_HOME → 67 GB landed on the wrong disk before catching it
- `huggingface-cli` is deprecated in `huggingface_hub` 1.x — must use `hf auth login --token` explicitly
- `tmux` not preinstalled, apt index stale
- `gcloud` not preinstalled
- Heredoc paste hangs at `>` continuation prompt in SSH shells; use `echo -per-line` form
- Multi-line `python3 -c "..."` paste picks up leading whitespace → `IndentationError`
- ADC authentication needs `gcloud auth application-default set-quota-project` afterward
- `rsync` also not preinstalled; kt has no git remote — use `scp` of just the `scripts/` dir

Stack installed on the pod: vLLM 0.11.0 (**too old** — will upgrade later), transformers 5.5.3, pydantic 2.12, xgrammar 0.1.25, litellm 1.83, google-genai 1.72, torchcodec 0.11, uv venv on Python 3.12. HF cache pre-warmed with Molmo 2-8B + Gemma 4-26B A4B + Gemma 4-31B (139 GB total, `/workspace/hf`). Vertex AI ADC landed on the pod after interactive `gcloud auth application-default login`, quota project set to `<GCP_PROJECT_ID>`.

**Runbook 03 dataset sampling first execution** (commit `d92f6dc`)

Ran runbook 03 and found all the placeholder field names in Step 1/2 were wrong. Real schema captured in the rewrite and in [computeruse-data-psai entity](entities/computeruse-data-psai.md):

- `category` = `BROWSER_TASK` / `COMPUTER_TASK` (not `task_type` = `browser`/`desktop`)
- `difficulty` is **UPPERCASE** — `EASY`/`MEDIUM`/`HARD` at 80/16/4 distribution
- No `is_duplicate` field; dedupe on `unique_data_id`
- `video_file` (not `video_path`), `dom_snaps_file` presence (not a `dom_available` bool)
- **`events` is the real primary ground truth** — 100% populated JSON mouse/keyboard log with monotonic timestamps; `task_name` is secondary; `reasoning_steps` is only ~22% populated and should not be the main truth source
- `screenshots` field holds PIL images inline — `remove_columns(["screenshots"])` is mandatory before streaming, else ~5× slowdown
- Parquet shards are sorted; `shuffle(seed=42, buffer_size=5000)` is mandatory before sampling, else the first ~500 rows are all BROWSER/EASY

Category distribution is **71% BROWSER / 29% COMPUTER** on the shuffled stream, aggregated from three source benchmarks: 54% Web Bench / 34% Proprietary / 12% Web Voyager.

**Biggest finding**: durations are asymmetric by category. BROWSER median 210s / max 311s (10 clips), COMPUTER median 35s / max 95s (10 clips). Browser clips 3-5× overflow Gemma 4's 60s cap. Presented a 5-option decision gate to Alberto; **chose option 5**: segment each video into `ceil(duration/60)` chunks of 60s, re-encode with `libx264 veryfast crf 23` for frame-accurate boundaries, slice `events` JSON per time window. Resulted in **20 tasks → 48 chunks** (BROWSER 10→36, COMPUTER 10→12). 5 models × 48 chunks = 240 inference calls (2.4× original 100-call budget). Task stays the statistical unit via chunk-score averaging. Downstream runbooks 06/07 need chunk-aware rewrites before first execution — flagged in the study page.

Also pushed runbook 03 findings to the entity page and study page in commit `92e8836` (real schema, real distribution, chunking methodology, corrected harness sketch, 240-call budget).

**Runbook 04 vLLM serving — first execution + strategy pivot**

Attempted Molmo 2 serve on vLLM 0.11 with the original speculative flag set. Two cascade failures:

1. First attempt: `vllm 0.11 + transformers 5.5` = `AttributeError: TokenizersBackend has no attribute all_special_tokens_extended` at tokenizer init. Hot-patched `vllm/transformers_utils/tokenizer.py:99` with a `getattr` fallback. Serve progressed further.
2. Second attempt: serve came up but logged `TransformersForMultimodalLM has no vLLM implementation, falling back to Transformers implementation` + `All limits of multimodal modalities supported by the model are set to 0, running in text-only mode`. **Molmo 2 was up but silently serving in text-only mode.** Root cause: vLLM 0.11 has NO `Molmo2ForConditionalGeneration` in its model registry — only `MolmoForCausalLM` (Molmo 1, image-only). Fell back to generic Transformers path which only saw `image` modality, then our `image: 0` zeroed it out.

Paused and asked Alberto: what does `../molmo-video-analyzer` do? **Turns out it's his own working Molmo 2 pipeline** — the kt is specifically a knowledge base **for** that project, and the sibling had the proven vLLM flag set the whole time. Ran a thorough Explore-agent ingest of the sibling (reported in `raw/sibling-molmo-video-analyzer-project.md`) and pulled out:

- Container pin is `vllm/vllm-openai:latest` (README's "0.18.0" label is stale — runs current at pull time)
- **The real working flag set**: `'{"image": 4, "video": 1}'` JSON form (image MUST be > 0), `--allowed-local-media-path`, `--trust-remote-code`, `--enforce-eager`, `--max-num-batched-tokens == --max-model-len`
- **Video payload pattern**: `{"type": "video_url", "video_url": {"url": "file:///data/..."}}` via OpenAI SDK with a `file://` URI pointing inside the server mount — NOT base64, NOT image_url, NOT a custom type
- **Validated empirical data on psai**: Exp 030 ran Molmo 2-8B on psai sample 5 (119s Squarespace clip) in 30.5s on an RTX 4090, generated a valid 10-step SOP. Exp 031 ran Gemma 4-E4B baseline (native transformers, 29.6s, better text reading). Exp 032 attempted TQ4 integration but hit transformers 5.x API incompatibilities (filed as known issue).
- **Contradiction in sibling docs**: README says "30-55s sweet spot" but `molmo-video-analyzer.toml` says `max_clip_duration = 16` (32 frames @ 2 fps). The toml is the runtime truth.
- Sibling's `pyproject.toml` has **no `litellm` and no `google-adk`** — the README's "LiteLLM wrapper + Google ADK" tech stack line is aspirational or experiment-only. Uses OpenAI Python SDK directly.

**Fix applied**: upgraded vllm 0.11 → 0.19 via `uv pip install --upgrade vllm`. That also auto-downgraded transformers 5.5.3 → 4.57.6 (vllm's default pin) which would break Gemma 4 — Alberto flagged this as "it's a bad vllm thing I asked them to fix twice". Force-reinstalled `transformers>=5.5`; vllm 0.19 tolerates the upgrade and both `Molmo2ForConditionalGeneration` and `Gemma4ForConditionalGeneration` appear in the registry. vllm 0.19 also **no longer calls** `all_special_tokens_extended` so the earlier hot-patch is obsolete.

**Second serve attempt with the sibling's flag set succeeded.** Molmo 2-8B: `Resolved architecture: Molmo2ForConditionalGeneration`, 8 shards loaded in ~90s, GPU climbed 0 → 17 GB (weights) → 70.9 GB (with KV cache), `Application startup complete`. `/v1/models` returned the model. Text-only structured output sanity check returned `{"greeting": "Hello", "year": 2020}` — xgrammar working end-to-end. Molmo 2 portion of runbook 04 is green; Gemma 4 portion untested.

**Wiki updates** (pending commit):

- New entity page `wiki/entities/molmo-video-analyzer-project.md` — sibling-project reference with full flag analysis, video payload pattern, Exp 030/031/032 findings, contradiction notes, infrastructure gotchas
- New raw file `raw/sibling-molmo-video-analyzer-project.md` — exhaustive extraction with file:line citations
- Updated `wiki/concepts/hf-vs-vllm-for-video.md` — four discoveries-logged corrections:
  1. "Molmo 2 video is vLLM-only" claim rewritten (Molmo 2 HF path works via custom code)
  2. vLLM flag set corrected to sibling's proven form (no `num_frames` hints, no `frame_recovery`, `image: 4` not 0)
  3. "LiteLLM + Google ADK" claim retracted (neither is in sibling's pyproject.toml)
  4. Pragmatic-choice section flipped to vLLM-primary (mirrors sibling) from HF-primary
- Updated `wiki/runbooks/04-vllm-serving.md` — 9 discoveries logged, Steps 2/4/5 rewritten with corrected flag sets, ports shifted 8001/8002 → 8010/8020 (8001 is RunPod nginx), added `PYTHONUNBUFFERED=1` + `--enforce-eager` + `--allowed-local-media-path /workspace` + vllm version requirement ≥ 0.19 + post-install transformers force-upgrade step
- Updated `wiki/index.md` — new "Sibling projects" subsection under Tools with the molmo-video-analyzer entity link

**Open question flagged for runbook 05**: the sibling uses OpenAI SDK directly. Our harness plans to use LiteLLM. Whether LiteLLM correctly passes the `video_url` content type through to the `hosted_vllm/` provider is **unverified** and must be smoke-tested before runbook 06's main harness runs.

**Next up** (after committing this batch): resume runbook 05 — the 2×2×3 smoke test for format tax × schema ordering, which is also the gate that tests video + structured output end-to-end on real psai chunks.

## [2026-04-11] gepa-adk ingest — the tool we needed for the pass-2 negative result

Right after committing the capability-ceiling Results + Findings (`61e4763`) with its "H1-H4 all failed" verdict, Alberto flagged that his own package `gepa-adk` is the tool the study should have used. Ingested today.

`gepa-adk` (PyPI, Alberto-Codes, Apache 2.0, v2.1.0) is an ADK-native evolutionary prompt optimizer built on the GEPA paper (arXiv:2507.19457). It evolves `LlmAgent.instruction` via genetic algorithm + critic-based scoring + Pareto frontier selection. Supports single agents, multi-agent groups, workflows (Sequential/Loop/Parallel), output schema evolution, generation config tuning, and **multimodal inputs including video**. The `examples/video_transcription_evolution.py` pattern maps 1:1 to our kt use case.

**Why this matters**: the pass-2 findings proposed three explanations for why hand-written per-model prompts failed: (1) judge-rubric bias, (2) prompt-specificity, (3) ceiling-vs-cooperation. Explanation (2) — "the prompts we wrote were just bad, better ones exist" — was unfalsifiable without a prompt-ablation. GEPA directly provides that ablation: evolve candidates against the existing 5-axis judge as the critic, and if the evolved prompts beat the first-pass generic, (2) is correct. If not, (1) is strongly supported and the capability ceiling is fundamentally a judge limit.

Committed in this session:

- `raw/gepa-adk-research.md` — exhaustive extraction with package facts, core API, the multimodal video trainset format, critic presets, and a fully pre-registered sketch for "capability-ceiling pass 3" including G1-G4 hypotheses, holdout design, cost estimate, and open questions before a real run
- `wiki/entities/gepa-adk.md` — first-class entity page with the runtime stack, the five evolution targets, relevance to the kt studies, planned pass-3 use, and 6 open questions that gate the actual execution
- `wiki/index.md` — new "Prompt evolution tools" subsection linking `gepa-adk`, separate from the "Finetuning tools" Unsloth entry
- `wiki/overview.md` — pending items revised to mark pass 2 as executed (failed) and pass 3 (gepa-adk) as the next branch. Finetune study branch reframed around Unsloth for Gemma 4 / HF-direct for Molmo 2.
- `wiki/entities/google-adk.md` — updated framing: ADK was previously "partially relevant" with eval framework skipped; now "relevant through gepa-adk as a foundation, not as a standalone eval tool"
- `wiki/studies/vlm-computer-use-capability-ceiling.md` — new "Pass 3 — GEPA-evolved prompts as the tiebreaker" subsection under Findings with the pre-registered G1-G4 hypotheses and methodology

**Sibling project reference confirmed**: `../molmo-video-analyzer` README lists gepa-adk in its tech stack as "genetic prompt optimization". The ingest closes a loop — the kt was built to ground decisions in that sibling project, and the sibling's own optimization tool is now first-class in the kt.

**Pass-3 pre-registered hypotheses** (committed):
- **G1**: at least one model's GEPA-evolved prompt beats its first-pass baseline by > 0.1 rubric points overall. If false, rubric-ceiling explanation (1) is supported.
- **G2**: Molmo 2 gets the biggest evolution win (+0.2 to +0.8). First-pass prompt was furthest from optimal.
- **G3**: Gemini 2.5 Pro moves < ±0.1. Near rubric ceiling already.
- **G4**: evolved prompts from different target models have qualitatively different structures. If they converge, there's a single "rubric-optimal" prompt.

**Open questions before running pass 3**:
1. vLLM `hosted_vllm/` path compatibility with ADK's `LlmAgent(model=LiteLlm(...))` — probably yes per sibling stack, but verify first
2. Critic noise handling — judge uses T=0.7 + 3-sample mean; GEPA defaults to 1-sample — wrap?
3. Vertex AI rate limits during evolution (10 iter × 4 workers × 20 trainset could hit 429)
4. Evolution seed: start from first-pass generic (high baseline) or minimal prompt (more room)?
5. Schema stability: lock the `VideoAnalysis` schema, only evolve instructions
6. Holdout source: same-dist psai holdout (fastest) vs cross-dataset (strongest validity)

**Not running pass 3 tonight.** The ingest is scaffolding + pre-registration. When the user is ready to execute, the full sketch and cost estimate are in `raw/gepa-adk-research.md`.
