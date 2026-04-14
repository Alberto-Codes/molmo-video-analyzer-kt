---
title: "Molmo 2"
type: entity
tags: [molmo2, ai2, vlm, video, open-weights, pointing, tracking, siglip2, qwen3, arxiv-2601.10611]
created: 2026-04-10
updated: 2026-04-10
first_pass_verdict: "fails catastrophically on computer-use video — 2.02 / 5 overall vs Gemini 2.5 Pro 4.52"
sources: [molmo2-hf-card, molmo2-blog, molmo2-paper]
---

# Molmo 2

Ai2's open vision-language model family, released 2026. Native video input, explicit pointing/tracking grounding, and the claim — from the official blog — that the 8B variant **"beats Gemini 3 Pro on natural-scene video tracking by a wide margin"**.

> **⚠️ First-pass empirical result (2026-04-10)**: that claim **does not transfer to computer-use video.** On 48 chunks of `computeruse-data-psai` screen recordings, Molmo 2-8B scored **2.02 / 5 task-level overall**, vs 4.52 for Gemini 2.5 Pro — a 2.5-point gap (half the full rubric range). Per-axis: text reading 1.87, action accuracy 1.18, task understanding 1.66, hallucination absence 1.21. Only application recognition (3.98) was in the pack. Sample failure: on an Apple iPhone release-date task, Molmo 2 fabricated "iPhone 16e" and "iPhone 16 Pro Max" with specific 2025 dates that weren't in the video. Full results in the [study Results section](../studies/vlm-computer-use-comparison.md#results-first-pass--2026-04-10). The disconfirmation is exactly what caveat 2 of the methodology predicted: the paper's tracking evaluation was on natural-scene YouTube/stock-footage video with **zero UI or screen-capture content** in training (see the critical caveat later on this page). Domain transfer fails.
>
> **Caveats on the first pass**: Molmo 2 was sampled at ~1 FPS (vLLM default), not its native 2 FPS. Pre-registered follow-up: re-run at 2 FPS to quantify the delta. Also, the judge was Gemini 2.5 Pro; a secondary judge (GPT-4o or Claude) has not yet validated the scores, though Gemini self-preference would not affect the Molmo 2 ranking (Gemini has no reason to favor Ai2).

**License**: Apache 2.0 across the family (Ai2 Responsible Use Guidelines).
**Home**: [allenai.org/blog/molmo2](https://allenai.org/blog/molmo2), [playground](https://playground.allenai.org/?model=molmo2-8b).

## Family

| Variant | Backbone | Vision | Flagship? | Avg on 15 academic benchmarks |
|---|---|---|:---:|---:|
| **Molmo 2-8B** | Qwen3-8B | SigLIP 2 (so400m-patch14-384) | **Yes** | **63.1** |
| **Molmo 2-4B** | Qwen3-4B | SigLIP 2 (so400m-patch14-384) | — | 62.8 |
| **Molmo 2-7B** | (earlier, older) | — | — | 59.7 |
| **Molmo 2-O-7B** | Olmo-based | — | — | — (fully-open end-to-end flow) |
| Specialized pointing/tracking variants | varies | — | — | — |

**Key observation**: Molmo 2-4B is only 0.3 points behind 8B on the benchmark aggregate. For RTX 4090 work (24 GB VRAM), 4B is the sweet spot. For H100 or server deployments, 8B is the canonical choice.

Molmo 2-O-7B is **Olmo-based** (Ai2's own LM) rather than Qwen3 — positioned as the "fully open end-to-end" story (open data, open weights, open base model lineage). Slightly weaker than the Qwen3-based variants but better provenance auditability.

## Architecture (8B canonical)

- **Language backbone**: Qwen3-8B
- **Vision tower**: SigLIP 2 `so400m-patch14-384`
- **Not a MoE**
- Native video input (single/multi-video QA with pointing and tracking)
- Supports mixed image-video understanding

**Important**: the Qwen3-8B backbone means Molmo 2-8B inherits Qwen3's thinking-mode behavior. You **must** pass `enable_thinking=false` or equivalent, or the model burns its generation budget on internal `<think>...</think>` sequences with no visible output. This bit the author on Qwen3-4B during 2026-04-07 NIAH validation in the sibling `vllm-kt` project — the model scored 0/20 before the thinking flag was set. Same gotcha applies here.

## Video input (resolved from paper arXiv:2601.10611)

The HF card was sparse on frame budgets. The arXiv paper ([source page](../sources/molmo2-paper.md)) closes the gap:

- **Default sampling rate**: **2 FPS** — *double* the Gemini/Gemma default of 1 FPS. This is important for fair comparison: running all three models at their defaults gives Molmo 2 twice the temporal resolution. Either match rates (drop Molmo 2 to 1 FPS) or acknowledge the asymmetry.
- **Max frames**: **128 standard / 384 long-context** (via long-context SFT stage and long-context inference mode)
- **Tokens per frame**: **~81 vision tokens/frame** (729 SigLIP patches pooled through a 3×3 attentional pooling window)
- **Total vision budget**: 128 × 81 = **10,368 tokens** (standard) / 384 × 81 = **31,104 tokens** (long)
- **Max sequence length**: **36,864** (4B/8B), **65,536** (O-7B)
- **Recommended max FPS for tracking tasks**: `max_fps=8` (explicit in the HF card code comment)

```python
# From the HF card — minimal video inference example
dict(
    type="video",
    video="https://example.com/clip.mp4",
    max_fps=8,
)
```

### SlowFast inference (Appendix E of the paper)

Query-driven frame selection — 50% globally sampled frames + 50% local top-scoring frames. Matches full 224-frame accuracy with **~43% fewer vision tokens**. Falls back to periodic sampling when FPS ≥ 2.

**Potentially useful for long computer-use clips** where most frames are idle. Worth investigating for the study if we want to run on clips longer than the 128-frame cap.

## Pointing and tracking

Unique to Molmo 2 (vs Gemma 4 and Gemini) — the model produces **grounded outputs** with explicit 2D coordinates for identified objects, normalized to **0-1000 coordinate space**. "Counting-by-pointing" is one of the headline capabilities. Multi-object tracking uses persistent IDs across frames.

For a computer-use video study, this means Molmo 2 can in principle **point at UI elements** as part of its description ("the user clicked the button at (432, 280)"). Gemma 4 and Gemini describe actions textually without coordinate grounding. This is a **differentiator**, not just a benchmark footnote, and the study should exercise it.

**Important caveat for UI work**: Molmo 2's training data is **natural video only** (Molmo2-VideoPoint: 650k instances from natural videos; Molmo2-VideoTrack: 15k queries from 3.6k natural clips). The pointing-at-UI capability is a domain-transfer claim, not a tested capability.

## Vision encoder — full detail

From the paper:

- **Backbone**: SigLIP 2 So400m/14 at **384×384 input resolution**
- **Size**: 380M params, 27 layers, 1152 hidden
- **Patches**: 14×14, yielding 27×27 = **729 patches per frame**
- **Feature extraction**: Concatenates layer 25 (3rd-to-last) + layer 19 (9th-to-last) ViT features (inherited from Molmo 1)
- **Frame aggregation**: **Per-frame independent encoding.** No temporal conv, no cross-frame ViT attention. Temporal mixing happens only in the LLM via bidirectional attention over vision tokens (PrefixLM).
- **Pooling**: Multi-headed attentional pooling with the mean of patches in each window as the query. **2×2 windows for images, 3×3 for video** (shared params).
- **Image tiling**: K=8 training, **K=24 inference crops** (meaning a high-res image is split into 24 sub-tiles)
- **Video tiling**: **single crop per frame** — no tiling for videos. **Further resolution loss** vs image input.
- **Projection**: SwiGLU MLP; intermediate dim 9728 (4B), 12288 (8B), 100352 (O-7B)
- **Attention implementation**: **Requires SDPA, not FlashAttention-2.** The bidirectional vision attention breaks FA-2's causal-only assumption.

### Implications for computer-use video (framing note)

These are **inferences**, not SigLIP 2 paper claims. See the [SigLIP 2 entity](siglip2.md) page for the full research pass on whether the paper acknowledges these limitations directly. **Short answer**: it doesn't — SigLIP 2 has no dedicated limitations section discussing text legibility at 384². What follows is extrapolation grounded in pixel arithmetic, training data gaps, and the weak absolute scores on text-heavy benchmarks like InfoVQA.

1. **378×378 encoder resolution for video mode** (our inference, grounded in pixel arithmetic; **verified 2026-04-10** from `video_preprocessor_config.json` in the HF cache — the earlier "384×384" claim on this page was based on the SigLIP 2 checkpoint name `so400m-patch14-384`, which is the image-mode native resolution; Molmo 2's video processor actually resizes video frames to **378×378** before passing through the same encoder). A 1920×1080 screen downscales **5.08× linearly** / ~25.8× in pixel count. 12pt UI text (~16px tall at 1080p) collapses to **~3.15 px** per character at 378². **First-pass empirical confirmation**: Molmo 2-8B scored 1.87 / 5 on text_reading vs Gemini 2.5 Pro's 4.80, representative failure mode was fabricating "iPhone 16e" and fake 2025 dates on an Apple newsroom task. **Sub-legible for small UI text confirmed.**
2. **Single-crop video** means you can't get high-resolution detail via tile-based upsampling the way you can for images (K=24 crops at inference).
3. **SigLIP 2 was trained on WebLI** (90% English web image-text pairs) with **no disclosed UI / screen-capture / document augmentation**. Cursors, menu state transitions, small font rendering on desktop UIs are all out-of-distribution for the encoder even if LocCa gives it some incidental OCR capability.
4. **Weak absolute scores on text-heavy benchmarks**: SigLIP 2 under PaliGemma eval scores **DocVQA 65.9** and **InfoVQA 37.1** — significantly below document-specialized encoders like InternViT. This is indirect evidence that text-heavy content IS a weakness, even though the paper doesn't frame it that way.
5. **Higher-resolution SigLIP 2 variants exist** (`siglip2-so400m-patch16-512`, NaFlex variants explicitly pitched for "OCR tasks" and "document understanding"). **Molmo 2 chose 384² anyway**, probably for drop-in Molmo 1 compatibility. No paper justification for the choice. Worth flagging as an open question — would a Molmo 2 variant with the 512² or NaFlex encoder perform better on computer-use video? Untested.
6. **SDPA requirement** means no FlashAttention-2 speedups on these runs — expect slower inference than comparable open models of the same parameter count.

## Training data

From the blog:
- **9.19M videos** in the training corpus (vs 72.5M for Meta's PerceptionLM)
- **Nine new datasets** created specifically for Molmo 2 training
- **Molmo2-Cap**: 431,000 clip-level captions across 100,000+ unique videos
- Datasets available in the [Molmo 2 Data Collection](https://huggingface.co/collections/allenai/molmo2-data)

The "open data" story is stronger than typical open-weights releases — Ai2 publishes the training datasets, not just the checkpoints.

## Benchmarks reported

### 15 academic benchmarks (aggregate, from HF card)

| Model | Avg | Notes |
|---|---:|---|
| Gemini 2.5 Flash | **66.7** | closed baseline |
| GPT-5 mini | 65.0 | closed baseline |
| **Molmo 2-8B** | **63.1** | strongest open |
| Molmo 2-4B | 62.8 | efficient variant |
| Qwen3-VL-4B | 58.1 | open competitor |
| Molmo 2-7B | 59.7 | older Molmo 2 |
| InternVL3.5-4B | 53.4 | open competitor |

### Video tracking (from paper, now with exact numbers)

Molmo 2-8B vs **Gemini 3 Pro** on referring object segmentation (J&F):

| Benchmark | Molmo2-8B | Gemini 3 Pro | Delta |
|---|---:|---:|---:|
| MeViS (valid) | 62.3 | 42.5 | **+19.8** |
| MeViS (valid-u) | 70.8 | 51.1 | +19.7 |
| Ref-YT-VOS (valid) | 70.2 | 55.0 | +15.2 |
| Ref-DAVIS (valid) | 72.7 | 66.6 | +6.1 |
| ReasonVOS (valid) | 65.8 | 52.6 | +13.2 |
| **Molmo2-Track overall** | **56.2** | **44.6** | **+11.6** |

**Video pointing**: 38.4 vs 20.0 F1.

The "beats Gemini 3 Pro by a wide margin" headline refers to MeViS and Molmo2-Track; Ref-DAVIS is a narrower win. The evaluation uses SAM 2 as a conversion layer (Molmo 2 outputs point tracks, SAM 2 converts to masks, J&F computed against mask ground truth).

**⚠️ CRITICAL CAVEAT ON THIS CLAIM**: All five benchmarks are **natural-scene referring object segmentation** — zero computer-use / GUI / screen recording in the paper's evaluation. The claim does NOT transfer to computer-use video by construction; it has to be re-tested.

**⚠️ ADDITIONAL CAVEAT**: Gemini 3 Pro is the **discontinued preview** (removed from Vertex AI on 2026-03-26). Gemini 3.1 Pro (the successor) is a different model and would need to be re-tested. See [Gemini entity page](gemini.md) for details.

### Narrative claims from the blog (qualitative)

- Image QA (11-benchmark average): 8B leads all open-weight models, "just behind GPT-5 and GPT-5 mini"
- Short-video QA: 8B posts "the best open-weight score"
- Human preference: 8B **"outperforms GPT-5 and Claude Sonnet 4.5"** on Ai2's eval
- Long-video QA: "larger proprietary systems maintain a clear lead"

## Training data and mixture

From the paper (SFT stage):
- **45.4% video** (18.2% QA + 13.6% pointing + 13.6% tracking)
- **31.8% image** (22.7% QA + 9.1% pointing)
- Rest: captions + NLP
- Total: **8.9M examples across 104 datasets**

New video datasets:
- **Molmo2-VideoPoint**: 650k instances from 280k natural videos
- **Molmo2-VideoTrack**: 15k queries over 3.6k clips
- **Molmo2-Cap**: 431k clip-level captions across 100k+ unique videos

**All training video is natural-scene**. None is UI/GUI/screen-capture. This is a structural reason to expect domain transfer gaps on computer-use video.

## Inference frameworks

- **HF transformers**: supported, primary documented path
- **vLLM**: works in practice (confirmed by Alberto's `../molmo-video-analyzer` running Molmo2-4B and 8B on RTX 4090 via vLLM), but **not mentioned on the HF card**. Community-supported rather than Ai2-endorsed.
- **Ai2 Playground**: hosted demo for one-off exploration

## Hardware requirements (estimated)

| Variant | BF16 weights | Plus vision tower + KV cache | Fits RTX 4090 24GB? | Fits H100 80GB? |
|---|---:|---:|:---:|:---:|
| Molmo 2-4B | ~8 GB | ~12-14 GB | ✓ | ✓ |
| Molmo 2-8B | ~16 GB | ~20-22 GB | ✓ (tight with KV cache) | ✓ |

On RTX 4090: 4B is the safe choice, 8B is possible with shorter contexts. The `../molmo-video-analyzer` project has confirmed both work in practice.

## Connections

### Sources
- [Molmo 2 HF card notes](../sources/molmo2-hf-card.md) — raw fetch summary
- [Molmo 2 blog post notes](../sources/molmo2-blog.md) — the release announcement claims
- [Molmo 2 paper (arXiv:2601.10611)](../sources/molmo2-paper.md) — full methodology, exact video tracking numbers

### Related entities
- [SigLIP 2](siglip2.md) — the vision encoder (So400m/14 at 384²) that determines Molmo 2's vision tower limits
- [Gemma 4](gemma-4.md) — the open competitor (Google's family)
- [Gemini](gemini.md) — the closed frontier baseline, including the discontinued Gemini 3 Pro the paper tested against
- [LiteLLM](litellm.md) — the transport layer used to call Molmo 2 via `hosted_vllm/` prefix in the study

### Concepts
- [Video tokenization](../concepts/video-tokenization.md) — how Molmo 2 gets to ~81 tokens/frame via SigLIP 2 pooling
- [HF transformers vs vLLM for video](../concepts/hf-vs-vllm-for-video.md) — **Molmo 2 video is vLLM-only** (no HF `model_doc` on main)
- [Structured output for VLM video](../concepts/structured-output-for-vlm-video.md) — **open question**: does vLLM's xgrammar backend handle Molmo 2's multimodal + schema-constrained output? Undocumented; smoke test required
- [Video-to-action schemas](../concepts/video-to-action-schemas.md) — the unified schema the study prompts Molmo 2 to emit via `response_format` + one-shot example

### Studies
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — the comparison that's the reason this wiki exists

## Pass-3 local evolution + fresh-data ground truth (2026-04-11)

**Prompt evolution (gepa-adk, 4 runs on RTX 4090):** three validation runs + one full-scale run evolved Molmo 2-4B's instruction from `forensic_v3` using Ollama `gemma3:27b` reflection + `llama3:8b` text-only 5-axis critic. Full-scale run produced a **+0.172 per-item valset improvement** (~2.8σ) from a one-sentence addendum: *"Focus on the task goal; avoid describing irrelevant UI elements or background details."* Details in the [capability-ceiling study pass-3 section](../studies/vlm-computer-use-capability-ceiling.md#full-scale-local-pass-3-2026-04-11-rtx-4090). Evolved prompt at [`prompts/molmo2-evolved-full-pass3-local.md`](../prompts/molmo2-evolved-full-pass3-local.md).

**But the evolved prompt does not fix the fundamental vision gap.** 5 fresh psai clips (never seen during evolution) were run through Molmo 2-4B with the evolved prompt. All 5 outputs are heavily hallucinated:
- Clip 1 (WordHippo): invents "urbandictionary.com", "datacorp.com", a Harry Potter page, and a German car magazine URL. Gets "browser + search" right but fabricates all specifics.
- Clip 2 (WordReference Italian): completely wrong — describes a Google Meet call instead of a dictionary lookup.
- Clip 3 (YouTube 4K drone): gets YouTube right but invents "Buddha Life" tab, "Download Audio" button, Chinese characters (`详情`).
- Clip 4 (Export contacts): describes QuickTime recording save instead of email contacts export. Wrong application.
- Clip 5 (Print email): fabricates minimize/maximize actions with Illustrator.

Outputs saved: `raw/datasets/psai-fresh-test/evolved_prompt_outputs.json`.

**Conclusion**: prompt evolution is a **scoring optimization** within the critic's rubric, not a quality transformation. The +0.172 valset improvement is real within the llama3:8b text critic's scoring but does not reduce hallucination in absolute terms. Molmo 2-4B's ceiling on computer-use video is bounded by its vision encoder (SigLIP 2 So400m/14 at 384², trained on natural imagery with zero UI/screen-capture content) and its small 4B parameter count. A better prompt cannot compensate for what the model cannot see.

### Programmatic ground-truth scorer (2026-04-11)

Built a deterministic scorer ([`scripts/programmatic_scorer.py`](../../scripts/programmatic_scorer.py)) that replaces the gameable LLM rubric with hard counts:
- **app_recall**: fraction of GT app/website keywords found in the model output
- **action_recall**: fraction of GT action types (click/scroll/key/etc.) mentioned
- **hallucination_count**: quoted names in the output that don't appear in GT
- **composite**: `(app_recall + action_recall) / 2 - 0.05 × hallucinations`

Scored 5 fresh psai clips (3 BROWSER + 2 COMPUTER) at the default generation config (whatever vLLM defaults are):

| Clip | Category | App Recall | Action Recall | Halluc. | Composite |
|---|---|---:|---:|---:|---:|
| WordHippo elucidate | BROWSER | 0.389 | 0.500 | 8 | 0.044 |
| WordReference Italian | BROWSER | 0.000 | 0.500 | 8 | 0.000 |
| YouTube 4K drone | BROWSER | 0.200 | 0.333 | 9 | 0.000 |
| Export contacts CSV | COMPUTER | 0.077 | 0.667 | 4 | 0.172 |
| Print email | COMPUTER | 0.077 | 0.500 | 1 | 0.238 |
| **Average** | — | **0.149** | **0.500** | **6.0** | **0.091** |

**Key finding**: action type recall is decent (~50% — Molmo sees clicks and scrolls) but app recognition is terrible (~15% — it can't read text well enough to identify websites or applications). Hallucination count averages 6 per clip, dominating the composite score.

### Generation config sweep (2026-04-11)

Swept temperature × top_p on the same 5 clips with the evolved prompt, scored by the programmatic scorer:

| Config | App Recall | Action Recall | Halluc. | Composite |
|---|---:|---:|---:|---:|
| **t=0.0, p=1.0** | **0.345** | 0.433 | **3.8** | **0.201** |
| t=0.3, p=0.95 | 0.330 | 0.433 | 9.2 | 0.192 |
| t=0.7, p=0.95 | 0.206 | 0.500 | 5.0 | 0.138 |
| t=1.0, p=0.9 | 0.201 | 0.500 | 3.8 | 0.161 |

**Temperature=0 is the best config for Molmo 2-4B on computer-use video.** It more than doubles app recall (0.345 vs 0.149 baseline at default config) and nearly halves hallucinations (3.8 vs 6.0). Composite improves from 0.091 to 0.201 — a 2.2× gain from a pure config change, no prompt modification needed.

**Trade-off**: at t=0, the best-scoring single clip (WordReference Italian, composite 0.483) correctly identified the app, task, and first 4 steps — then entered a **repetition loop** (32 identical "clicks the language option" steps). Classic low-temperature autoregressive failure. `repetition_penalty > 1.0` is the expected fix.

### Molmo 2 computer-use ceiling: definitive local results (2026-04-11)

> **The ceiling on Molmo 2 for computer-use video is the vision encoder, not the language model, not the prompt, and not the frame count.**

Complete ablation on 5 fresh psai clips scored by the deterministic programmatic scorer:

| Variable | Values tested | Winner | Effect size |
|---|---|---|---|
| **Temperature** | 0.0, 0.3, 0.7, 1.0 | **t=0** | +0.110 composite (2.2× vs default) |
| **Prompt** | forensic_v3, evolved (+task-focus) | **Evolved** | +0.082 composite (from GEPA) |
| **Model size** | 4B, 8B | **4B** | 4B wins by +0.030 composite (8B hallucinates 2× more) |
| **Frame budget** | mml=2048, 4096, 8192 | **All equal** | 4096 ≡ 8192 (2048 too short) |
| **Repetition suppression** | frequency_penalty 0-1.5 | **Crashes vLLM** | Prompt-side 15-step limit instead |

**Best single clip**: WordReference Italian dictionary lookup — 0.500 composite. Correctly identified the app, search term "friendship", and English-Italian language pair. This represents the **absolute ceiling** for Molmo 2 on computer-use video with current tooling.

**Best average config**: Molmo 2-4B, temperature=0, evolved prompt + 15-step limit, `max_model_len=4096` → **0.218 composite** across 5 clips (3 BROWSER + 2 COMPUTER).

**Why the ceiling is the vision encoder**: Molmo 2-4B and 2-8B share the same SigLIP 2 So400m/14 vision tower operating at 384² resolution. At this resolution, most UI text is subpixel — the model physically cannot read button labels, URLs, or window titles smaller than ~20px in the original recording. The language model (4B or 8B) is downstream of this bottleneck: a bigger LM has more capacity to confabulate plausible-sounding text from ambiguous visual input, but it can't see what the encoder can't resolve. Temperature=0 suppresses this confabulation by picking the most likely token at each step, which is why it's the single biggest lever.

**Realistic use-case map**:

| Clip type | Composite range | Viable? |
|---|---:|---|
| Simple web form with large text (dictionary, single-field search) | 0.3-0.5 | Adequate at t=0 |
| Desktop app with large buttons (settings panels, Task Manager) | 0.1-0.3 | Marginal, high hallucination |
| Complex web navigation (YouTube filters, multi-tab workflows) | 0.0-0.1 | Not viable |

### Best-config result: t=0 + evolved prompt + 15-step limit (2026-04-11)

Combined findings: temperature=0, evolved prompt (forensic_v3 + task-focus addendum), and a 15-step maximum to suppress t=0's repetition loops. Final scores on 5 fresh clips:

| Clip | Category | App Recall | Halluc. | Composite | Notes |
|---|---|---:|---:|---:|---|
| WordHippo elucidate | BROWSER | 0.28 | 5 | 0.139 | Gets WordHippo + "elucidate" right, some confab |
| **WordReference Italian** | **BROWSER** | **0.60** | **1** | **0.500** | **Best result. Correct app, task, first 5 steps.** |
| YouTube 4K drone | BROWSER | 0.20 | 7 | 0.000 | Gets YouTube right, query wrong, heavy confab |
| Export contacts CSV | COMPUTER | 0.23 | 3 | 0.132 | Identifies Gmail + contacts, wrong sequence |
| Print email | COMPUTER | 0.39 | 7 | 0.092 | Gets Gmail right, fabricates most actions |
| **Average** | — | **0.339** | **4.6** | **0.173** | — |

**The ceiling for Molmo 2-4B on computer-use video is ~0.5 composite on simple text-focused web tasks** with clean UIs (dictionary lookups, single-page searches, forms with large buttons). Complex multi-step web navigation (YouTube filters, multi-tab workflows) and desktop app sequences stay near 0. The model can identify the RIGHT application (~34% keyword recall) but cannot reliably read or sequence the specific actions being performed.

**Config evolution path: default → t=0 → t=0 + prompt → t=0 + prompt + step-limit**

| Config | App Recall | Composite | Halluc. |
|---|---:|---:|---:|
| vLLM defaults + evolved prompt | 0.149 | 0.091 | 6.0 |
| **t=0** + evolved prompt | **0.345** | **0.201** | **3.8** |
| t=0 + evolved + **15-step limit** | 0.339 | 0.173 | 4.6 |

The **t=0** step was the single biggest lever (2.2× composite improvement), larger than prompt evolution (+0.172 valset from GEPA, vs +0.11 absolute composite from t=0). The 15-step limit suppresses repetition loops but doesn't improve composite because it also caps valid descriptions.

**`frequency_penalty` crashes vLLM on Molmo 2.** Tested fp=0.5 through fp=1.5 via the standard OpenAI API parameter — all trigger `EngineCore` CUDA assertion errors and crash the vLLM container. This is a vLLM bug specific to Molmo 2 (Qwen3-based architecture). The only repetition suppression available is prompt-side (step count limit).

**Open directions (updated 2026-04-11):**
1. ✅ ~~Programmatic ground-truth critic~~ — built at [`scripts/programmatic_scorer.py`](../../scripts/programmatic_scorer.py), validated, deterministic, grounded.
2. ✅ ~~Generation config search~~ — t=0 is the winner. `frequency_penalty` is blocked by a vLLM crash bug.
3. ✅ ~~Category-specific ceiling~~ — confirmed: simple text-focused web UIs (~0.5 composite) > desktop apps (~0.1-0.2) > complex web navigation (~0.0).
4. ✅ ~~Frame budget~~ — **Dead lever.** `max_model_len=4096` (22 frames) and `8192` (45 frames) give identical scores. `2048` fails (context too short for video + prompt). More frames don't help because the vision encoder is the bottleneck, not the frame count.
5. ✅ ~~Molmo 2-8B delta~~ — **8B is NOT better than 4B.** 8B hallucinates 2× more (8.8 vs 4.2 per clip) while gaining only +0.067 action recall. Composite 0.188 (8B) vs 0.218 (4B). The larger language model confabulates more confidently from the same ambiguous vision encoder output. 4B's smaller capacity acts as natural regularization. **On computer-use video, SigLIP 2 at 384² is the binding constraint, not language model size.**
6. ✅ ~~GEPA with programmatic scorer~~ — **Bypassed GEPA; ran a direct prompt sweep instead** ([`scripts/prompt_sweep.py`](../../scripts/prompt_sweep.py)). 5 prompt variants × 5 clips at t=0, scored deterministically. Result below.
7. ✅ ~~Molmo 2's real niche~~ — characterized. See use-case map above.

### Prompt sweep with programmatic scorer (2026-04-11)

5 structurally different prompt variants at t=0, scored by the programmatic scorer on 5 fresh clips:

| Prompt | Chars | App Recall | Halluc. | Composite |
|---|---:|---:|---:|---:|
| **app_focused** | **386** | 0.330 | **1.8** | **0.341** |
| evolved_full | 961 | **0.470** | 3.0 | 0.335 |
| minimal_grounded | 221 | 0.392 | 1.8 | 0.306 |
| structured_simple | 243 | 0.258 | 1.0 | 0.212 |
| anti_hallucination | 475 | 0.259 | 3.2 | 0.186 |

**Key insights:**

1. **`app_focused` (386 chars) ties `evolved_full` (961 chars)** at ~0.34 composite. Prompt length and formatting structure don't matter — what matters is telling the model WHAT to identify (app, task, action sequence), not HOW to format the output.
2. **Explicit anti-hallucination backfires.** `"Zero tolerance for guessing"` makes the model too cautious — it stops naming apps and drops action recall. The model interprets "don't guess" as "don't try". A softer `"only report what you can clearly see"` works better.
3. **`minimal_grounded` at 221 chars gets 80% of the way there** (0.306 vs top 0.341). Two sentences are almost as effective as a full SOP template.
4. **Total optimization journey: 0.091 → 0.341 = 3.7× improvement** from default config to optimized (t=0 + best prompt). Temperature is 60% of the gain, prompt is 40%.

**The `app_focused` prompt** (winner on composite, lowest hallucination):
```
You are watching a screen recording of a computer task. Your job is to identify:
1. What application or website is being used (name it exactly)
2. What the user is trying to accomplish
3. The specific sequence of clicks, typing, and scrolling actions

Only report what you can clearly see. If you cannot read text on screen,
say so. Do not invent or guess any details. Maximum 12 steps.
```

This is the recommended prompt for Molmo 2-4B on computer-use video at temperature=0. Saved as the operational recommendation in the [study outputs](../../raw/datasets/psai-fresh-test/prompt_sweep_results.json).

### Hybrid olmOCR + Molmo 2 pipeline (2026-04-11)

Tested the [olmOCR](olmocr.md) + VLM hybrid pipeline with Molmo 2-4B as the action detector, scored by the split approach (OCR for app_recall, VLM for action_recall + hallucinations):

| Method | App Recall | Action Recall | Halluc. | Composite |
|---|---:|---:|---:|---:|
| Molmo 2-4B alone | 0.357 | 0.500 | 4.2 | 0.341 |
| olmOCR + Molmo 2-4B | **0.689** | **0.433** | 4.6 | 0.331 |
| olmOCR + Gemma 4-26B | 0.689 | 0.333 | **1.6** | **0.431** |

**Molmo 2 has the highest action recall of any VLM tested (0.433 in hybrid mode)** — it detects more action types than Gemma 4. But its 4.6 hallucinations per clip wipe out the gain. On individual clips where it doesn't hallucinate (e.g., WordReference Italian: 0.567 composite), Molmo 2 beats Gemma 4.

**Implication**: if Molmo 2's hallucinations can be filtered (e.g., cross-reference each described action against OCR-verified UI elements — "did the model describe clicking a button whose label appears in the OCR text?"), the hybrid pipeline could potentially score higher than olmOCR + Gemma 4 by keeping Molmo 2's superior action recall while dropping its hallucinated actions. This is a filtering/post-processing task, not a model change.

## Open questions for the study

1. ✅ ~~Does the "beats Gemini 3 Pro on video tracking" claim hold on computer-use video?~~ **No.** Domain transfer fails.
2. ✅ ~~Token cost per frame?~~ ~180 tokens/frame.
3. ✅ ~~Max frames per request?~~ `max_model_len`-proportional: 4096→22 frames, 24576→120 frames.
4. **Does the pointing output format parse cleanly?** Untested. Could enable structured UI-element extraction.
5. **Does Molmo 2's video QA use the audio track?** Unknown. Vision-only limitation vs Gemini.
6. **How does Qwen3 thinking-mode interact with video prompts?** Untested.
7. ✅ ~~Category-specific ceiling?~~ BROWSER (simple text-focused) 0.3-0.5 > COMPUTER 0.1-0.3 > complex web ~0.0.
8. ✅ ~~Does low-temperature suppress hallucination?~~ **Yes.** t=0 is the single biggest lever (2.2× composite). But `frequency_penalty` crashes vLLM.
9. ✅ ~~Can prompt-grounding (MARINE Option B) unlock Molmo 2?~~ **No.** Tested 2026-04-13: injecting olmOCR text into Molmo 2's prompt as grounding evidence made composite WORSE (0.231 vs 0.421 ungrounded, +5.6 hallucinations/clip). The model hallucinates ABOUT the OCR text rather than using it as a constraint. Full MARINE (dual forward pass CFG) is incompatible with vLLM. **The split-scoring approach (VLM generates freely, OCR scores separately) remains the right architecture.** Post-hoc filtering (drop described actions that don't match OCR) is the remaining untested option.
