---
title: "Structured output quality: does forcing JSON hurt VLM quality?"
type: concept
tags: [structured-output, json-schema, format-tax, reasoning-field-ordering, quality-literature]
created: 2026-04-10
updated: 2026-04-10
first_pass_spot_check: 2026-04-10
sources: [structured-output-quality-literature]
---

# Structured output quality

**The empirical question the [VLM comparison study](../studies/vlm-computer-use-comparison.md) has to answer.** Gemini's docs warn *"Using structured output on tuned Gemini models can result in decreased model quality"* without quantifying the magnitude. This page summarizes what published text-LLM literature says and what we should expect (and measure) for video-VLMs.

> **First-pass spot check (2026-04-10, n=1 chunk)**: structured output on Molmo 2-8B appears to produce **a much larger format-tax delta than the text-LLM literature predicted for open models.** Same video chunk (task 1 chunk 0, 60-second OBS + MS Word editing), same model, same prompt stem:
>
> - **Free-form**: correctly identified OBS Studio + MS Word, quoted visible text accurately ("The Future of Technology", "Calibri", "Key Focus Areas"), described the editing workflow coherently.
> - **Structured (xgrammar-enforced VideoAnalysis schema)**: **misidentified the app as "Open Interpreter"** (not in the video), produced only 2 nonsense steps, used an invalid timestamp format (`">23"` instead of `"00:23"`).
>
> The text-LLM literature predicted 5-15pp degradation on reasoning axes for open-weight models. What we saw on Molmo 2 video was **closer to a complete content collapse** — not a degradation, an inversion. If this replicates on a larger n, it would be a substantial new data point: format tax on video-VLMs may be categorically worse than on text-LLMs.
>
> This is an n=1 spot check. The proper study (cross-model × cross-chunk × cross-ordering) remains an **open research opportunity** — skip runbook 05's 2×2×3 matrix was descoped for cost, not because the question was answered. Anyone with pod time and 2-3 hours can publish the first public free-form vs structured delta on VLM video by running the descoped matrix.

## TL;DR

- **Text LLMs**: well-studied, actively contested. Headline drops are replication-fragile — Tam et al 2024 reported Claude-3-Haiku GSM8K −63pp under JSON, but dottxt's 2024 rebuttal showed matched-prompt + schema-aware runs **match or exceed free-form** on the same benchmarks.
- **Frontier closed models** (Claude 4.5 Haiku, GPT-5.4-nano, Grok-4.1, likely Gemini 2.5 Pro): near-zero or positive quality delta per the "Format Tax" 2026 paper. The gap has mostly closed for the strongest models.
- **Open-weight models**: 5-15pp drop on reasoning-heavy tasks is typical. Extraction tasks are near-zero.
- **Biggest single mitigation**: put reasoning / rationale / description fields BEFORE answer fields in the schema. Field ordering alone explains most of the published variance.
- **VLMs and video-VLMs**: **near-zero published work.** Our n=1 spot check on Molmo 2 suggests the effect may be much larger than on text-LLMs; a proper controlled study would produce the first direct free-form vs structured comparison for Molmo 2 and Gemma 4 on video, and the most rigorous test of Gemini's self-warning on video input specifically.

## What the literature says

### Tam et al 2024 — the canonical "structured hurts" paper

**"Let Me Speak Freely? A Study on the Impact of Format Restrictions on Large Language Model Performance."** arXiv:2408.02442, EMNLP 2024 Industry Track.

Headline findings across GPT-3.5, Claude-3-Haiku, Gemini-1.5-Flash, LLaMA-3-8B, Gemma-2-9B:

| Model | Task | Free-form | JSON-mode | Delta |
|---|---|---:|---:|---:|
| **Claude-3-Haiku** | GSM8K | 86.51% | 23.44% | **−63 pp** |
| LLaMA-3-8B | Last Letter | 70.07% | 28.00% | −42 pp |
| GPT-3.5 | Last Letter | 56.74% | 25.20% | −32 pp |
| Gemini-1.5-Flash | DDXPlus | 41.59% | **60.36%** | **+19 pp** |

**Core finding**: format restriction hurts reasoning, helps classification. This is the paper everyone cites when they say "structured output is bad".

### dottxt rebuttal — "Say What You Mean"

**dottxt blog, 2024**: replication of the Tam et al numbers with matched prompts and schema-aware structured prompts. Llama-3-8B results:

| Task | Unstructured | Structured |
|---|---|---|
| GSM8K | 0.77 | **0.78** |
| Last Letter | 0.73 | **0.77** |
| Shuffle Object | 0.41 | **0.44** |

**Structured matches or exceeds unstructured across the board.** dottxt identifies five methodology issues in Tam et al:

1. Different prompts across conditions (JSON prompt didn't include the schema)
2. No schema in the JSON prompt (just "emit JSON")
3. Claude-3-Haiku as parser (flexible regex outperformed 61% vs 57%)
4. Conflation of JSON-mode with structured generation
5. Prompt sensitivity dominating the measured effect

**Bottom line**: structured generation does not inherently hurt quality when matched prompts and schema-aware few-shot examples are used. The "structured hurts" claim is real but fragile.

### JSONSchemaBench — ICLR 2025

**Geng et al, arXiv:2501.10868.** 10K real-world JSON schemas, six frameworks (Guidance, Outlines, Llamacpp, XGrammar, OpenAI, Gemini).

Llama-3.1-8B-Instruct quality:

| Task | LM-only | Guidance (structured) |
|---|---|---|
| Last Letter | 50.7 | **54.0** |
| Shuffle | 52.6 | **55.9** |
| GSM8K | 80.1 | **83.8** |

Structured runs **matched or improved** on all three tasks. Attribute the edge to **token healing** — reducing tokenization boundary artifacts caused by grammar masking.

**Key takeaway**: the decoder-level engineering matters. `xgrammar` (what vLLM uses by default) is in the same class as Guidance. Proper implementation is not the bottleneck.

### The Format Tax — 2026

**arXiv:2604.03616**, most comprehensive study to date. Ten models including six open-weight (qwen3-32b/8b, olmo3.1-32b, olmo3-7b, smollm3-3b, nemotron3-nano) and four API (gpt-5-nano, gpt-5.4-nano, claude-haiku-4.5, grok-4.1-fast).

**Open-weight findings**:
- qwen3-8b: ~9.9pp average drop on MATH-500
- nemotron3-nano: 15.7pp drop on WritingBench (LaTeX format)
- qwen3-8b: 17.5pp drop on ZebraLogic (LaTeX format)

**Frontier API findings**:
- claude-haiku-4.5, grok-4.1-fast, gpt-5.4-nano: "near-zero or positive deltas without GCD across all tasks and formats"

**The critical decomposition**: format tax has **two sources**:
1. **Pre-generation prompt cost** — the prompt asks for JSON, which changes what the model generates (independent of decoder masking)
2. **Mid-generation mask cost** — token logit masking distorts the distribution during decoding

**Prompt cost often dominates.** This means decoder-level engineering (token healing, xgrammar improvements) can't close the gap on its own. **Prompt-level mitigation is the bigger lever.**

### Park et al NeurIPS 2024 — the mechanism paper

Demonstrated that constrained decoding **distorts the model's token distribution**. When high-probability tokens are masked, renormalization amplifies differences and produces **syntactically correct but semantically less-natural outputs**. This is why format tax exists at all, mechanistically.

## The single biggest mitigation: reasoning-first field ordering

**Across all four canonical papers** and multiple blog analyses, one mitigation comes up repeatedly:

> **Put reasoning / rationale / description fields BEFORE answer fields in the schema.**

Schemas like:
```json
{"answer": "...", "reasoning": "..."}  // BAD — forces commit before think
```

produce substantially worse outputs than:
```json
{"reasoning": "...", "answer": "..."}  // GOOD — think before commit
```

This is because the decoder generates field-by-field in schema order. If `answer` comes first, the model commits to an answer before generating any reasoning tokens, and the reasoning field becomes a post-hoc justification rather than a thinking process.

**For our schema**: the `description` field in each step already plays this role — it's a free-text explanation that comes before any commitment to action type or target. Good. But we should also make sure `intent` comes before `action`, which it currently does.

**Testable claim**: reversing the field order (`action` before `description`) should produce measurably worse outputs. The smoke test can verify this with minimal extra cost.

## VLM / video-VLM evidence gap

**No published paper directly measures** free-form vs JSON-schema-constrained quality delta for VLMs. **Zero for video-VLMs.**

Closest adjacent evidence:
- **Quantized VLM studies** (LLaVA-1.5 4-bit) document structured-extraction failure modes but are confounded with quantization
- **Grounded captioning** (Groma, MARINE, ICML 2025) shows forcing bbox emission slightly reduces hallucination at the cost of caption detail — the closest analog
- **Video-LLMs** (LLaVA-Video, Qwen2.5-VL, VideoLLaMA, Gemini video): zero

**This is a gap our smoke test fills.** Framing the result as "first public Format-Tax-style evaluation of open VLMs on video input" is defensible and publishable.

## Expected priors for the smoke test

Based on the text literature plus model-strength analogies:

| Model | Expected delta (free-form vs structured) | Confidence |
|---|---:|---|
| Gemini 2.5 Flash | ~0 pp on extraction, ~3pp on reasoning | High (frontier closed-weight matches Format Tax pattern) |
| Gemini 3.1 Pro | ~0 pp on extraction, ~2pp on reasoning | High (newer, stronger than 2.5) |
| Gemma 4-26B A4B MoE | 3-8 pp on reasoning-heavy axes | Medium (open-weight, but MoE active capacity is ~3.8B effective) |
| Gemma 4-31B dense | 3-10 pp on reasoning-heavy axes | Medium (open-weight, full 31B params) |
| Molmo 2-8B | 5-15 pp on reasoning-heavy axes | Medium (open-weight, Qwen3-8B backbone aligns with Format Tax's qwen3-8b findings) |

**All deltas should be substantially smaller** with reasoning-first field ordering than with answer-first. If our observed deltas exceed these priors, suspect prompt mismatch or ordering issues rather than a fundamental VLM finding.

## Smoke test revision

The study's pre-flight smoke test should isolate **two variables**, not one:

**Before** (single variable: output format):
- 5 clips × 3 models × **2 output formats** (free-form vs structured) = 30 calls

**After** (two variables: output format × schema ordering):
- 5 clips × 3 models × 2 output formats × **2 schema orderings** (reasoning-first vs answer-first) = 60 calls

Still cheap. Still fits in the same RunPod session. Produces **much stronger data** because it isolates the single biggest published mitigation.

**Schema ordering variants**:
- **Reasoning-first** (our current schema): `id`, `start`, `end`, **`description`, `intent`**, `action`, `observed_state`, `expected_outcome` — thinking fields before action field. This is what we planned.
- **Answer-first**: `id`, `start`, `end`, **`action`**, `description`, `intent`, `observed_state`, `expected_outcome` — action commitment before explanation. Stress test.

## What to actually measure in the smoke test

1. **Free-form vs JSON-schema on the same prompts** — give the schema in both conditions to avoid Tam's prompt-mismatch pitfall. Both use the one-shot example; the only difference is whether `response_format` is set.
2. **Both schema orderings** — reasoning-first and answer-first, to isolate the ordering effect.
3. **Deterministic parsing of free-form baseline** — regex or structured parser, NOT an LLM judge. (dottxt's 61% regex vs 57% LLM-judge difference is the warning.)
4. **Report deltas separately by axis type** — extraction axes (UI element recognition, action accuracy) vs reasoning axes (goal understanding, intent inference). Literature strongly predicts task-type moderation.

## Connections

### Sources
- [Structured output quality literature research notes](../../raw/structured-output-quality-literature.md) — full extraction with citations

### Concepts
- [Structured output for VLM video](structured-output-for-vlm-video.md) — the **mechanics** page. This page is the **empirical evidence** page. They're complementary.
- [Video-to-action schemas](video-to-action-schemas.md) — the schema shape. **Our current ordering is reasoning-first**, which the literature supports.
- [LLM-as-judge methodology](llm-as-judge.md) — judge protocol that scores both free-form and structured outputs. Warns against using LLM judge as a free-form parser (use regex/deterministic).

### Studies
- [VLM computer-use comparison study (first pass)](../studies/vlm-computer-use-comparison.md) — the spot-check that first measured format tax on Molmo 2 empirically
- [VLM computer-use capability ceiling (pass 2)](../studies/vlm-computer-use-capability-ceiling.md) — the pre-registered prompt-tuning study that failed, motivating a schema-evolution follow-up via gepa-adk

### Tools / related entities
- **[gepa-adk](../entities/gepa-adk.md)** — Alberto's evolutionary prompt optimizer. Its `SchemaConstraints` class **directly implements schema-as-an-evolution-target**: evolve Pydantic field names, descriptions, and ordering against the critic. This is the empirical tool for running the schema-ordering ablation (reasoning-first vs answer-first vs evolved) that the Tam / dottxt / Format Tax 2026 literature keeps flagging as the highest-leverage single fix for open-weight format tax. Not run yet; see the gepa-adk entity page's "Additional future uses" section #2 for a concrete schema-evolution sketch.

### Key papers (candidates for standalone source pages)
- **Tam et al 2024** — arXiv:2408.02442 — canonical "structured hurts" claim
- **dottxt rebuttal** — blog.dottxt.ai/say-what-you-mean.html — canonical "structured doesn't hurt when done right" rebuttal
- **Geng et al JSONSchemaBench** — arXiv:2501.10868 — ICLR 2025, framework comparison
- **"The Format Tax"** — arXiv:2604.03616 — 2026, most comprehensive, prompt-vs-decoder decomposition
- **Park et al NeurIPS 2024** — mechanism paper on distribution distortion

## Open questions

1. **Will VLMs show a larger or smaller format tax than text LLMs?** Zero prior art. Our smoke test will produce the first data point.
2. **Is Molmo 2's format tax predictable from Qwen3-8B's format tax?** Molmo 2 uses Qwen3-8B as its backbone. Format Tax 2026 has qwen3-8b numbers. We can check whether Molmo 2 falls on the same curve.
3. **Does the vision tower absorb any of the format tax?** Intuition: no, it's a decoder-side effect. But unmeasured.
4. **Is there a "format tax" for the per-frame vision tokens** specifically, or only for the text decoder? Harder to measure — would require a custom probe.
