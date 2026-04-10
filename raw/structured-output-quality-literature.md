# Structured output quality literature review

**Source**: research subagent, 2026-04-10. Targeted search for published evidence on whether forcing JSON-schema-constrained output degrades LLM or VLM quality.

## TL;DR

The question is **actively contested** in 2024-2026 literature. **Well-studied for text-only LLMs** (three canonical papers + blog rebuttals). **Nearly untouched for VLMs, effectively zero for video-LLMs.** Our smoke test would produce the first direct VLM evaluation for Molmo 2.

**Current consensus for text LLMs**:

1. **Format restriction hurts reasoning on open-weight models**, especially when reasoning must happen inside rigid schema fields
2. **Frontier closed-weight models have essentially closed the gap** (Claude 4.5 Haiku, GPT-5.4-nano, Grok-4.1, likely Gemini 2.5 Pro too) per the "Format Tax" 2026 paper
3. **Prompt engineering and field ordering can erase most of the delta** — the claim is fragile and replication-dependent
4. **The single biggest mitigation**: put `reasoning` / `thoughts` / `rationale` fields BEFORE `answer` fields in the schema. This alone explains most of the published variance.

**Expected priors for our VLM smoke test**:

- **Gemini**: ~0 pp delta (extraction-shaped task, frontier closed model)
- **Gemma 4**: ~3-10 pp delta on reasoning-heavy prompts
- **Molmo 2**: ~5-15 pp delta on reasoning-heavy prompts
- **All three**: substantially mitigated by reasoning-first schema ordering

If measured deltas are much larger, suspect prompt mismatch or schema-ordering issues, not a fundamental VLM finding.

## Canonical papers

### Tam et al 2024 — "Let Me Speak Freely?" (arXiv:2408.02442, EMNLP 2024 Industry Track)

The canonical "structured hurts" paper. Headline findings on GPT-3.5, Claude-3-Haiku, Gemini-1.5-Flash, LLaMA-3-8B, Gemma-2-9B across three modes (constrained decoding / format-restricting instructions / NL-to-format two-step):

- **Claude-3-Haiku on GSM8K: 86.51% → 23.44% (-63 pp)** — the most dramatic reported drop
- LLaMA-3 on Last Letter: 70.07% → 28.00% (-42 pp)
- GPT-3.5 on Last Letter: 56.74% → 25.20% (-32 pp)
- Classification tasks show the opposite: **Gemini on DDXPlus 41.59% → 60.36% (+19 pp)** under JSON

Core finding: **format restriction hurts reasoning, helps classification**.

### dottxt rebuttal — "Say What You Mean" (blog.dottxt.ai/say-what-you-mean.html, 2024)

Replicated Llama-3-8B with matched prompts and schema-aware structured prompts:

| Task | Unstructured | Structured |
|---|---|---|
| GSM8K | 0.77 | **0.78** |
| Last Letter | 0.73 | **0.77** |
| Shuffle Object | 0.41 | **0.44** |

Identified **five methodology issues** in Tam et al:
1. Different prompts across conditions
2. No schema in the JSON prompt (just "emit JSON", no structure)
3. Reliance on claude-3-haiku as a parser (flexible regex outperformed it 61% vs 57%)
4. Conflation of JSON-mode with structured generation
5. Prompt sensitivity dominating the measured effect

**Bottom line from dottxt**: structured generation does not inherently hurt quality when matched prompts and schema-aware few-shot examples are used.

### Geng et al — JSONSchemaBench (arXiv:2501.10868, ICLR 2025)

10K real-world JSON schemas, six frameworks (Guidance, Outlines, Llamacpp, XGrammar, OpenAI, Gemini). Llama-3.1-8B-Instruct results:

| Task | LM-only | Guidance |
|---|---|---|
| Last Letter | 50.7 | **54.0** |
| Shuffle | 52.6 | **55.9** |
| GSM8K | 80.1 | **83.8** |

Structured runs **matched or improved** on LM-only across all three reasoning tasks. Attribute Guidance's edge to **token healing** — reducing tokenization boundary artifacts caused by grammar masking.

**Key conclusion**: constrained decoding does not inherently degrade quality. **Tokenization and distribution shift are the failure mechanism when it does.**

### Le et al — "The Format Tax" (arXiv:2604.03616, 2026)

Most recent and most comprehensive. Ten models: six open-weight (qwen3-32b/8b, olmo3.1-32b, olmo3-7b, smollm3-3b, nemotron3-nano) + four API (gpt-5-nano, gpt-5.4-nano, claude-haiku-4.5, grok-4.1-fast). Benchmarks: MATH-500, GPQA-Diamond, ZebraLogic, WritingBench.

**Open-weight**:
- qwen3-8b: ~9.9 pp avg drop on MATH-500
- nemotron3-nano: 15.7 pp drop on WritingBench (LaTeX format)
- qwen3-8b: 17.5 pp drop on ZebraLogic (LaTeX format)

**Frontier API**:
- claude-haiku-4.5, grok-4.1-fast, gpt-5.4-nano: "near-zero or positive deltas without GCD across all tasks and formats"

**Benchmark-specific**:
- GPQA-Diamond: mostly robust (7/48 cells significant)
- MATH-500: most affected (41/48 cells show degradation)

**Critical decomposition**: identifies **two sources of loss**:
1. **Format-requesting prompt cost** (pre-generation) — the prompt asks the model to produce JSON, which changes what it generates
2. **Constrained-decoding mask cost** (during generation) — token logit masking distorts the distribution

**Prompt cost often dominates**, which means decoder-level engineering (like xgrammar token healing) can't close the gap on its own. Prompt-level mitigation is the bigger lever.

### Park et al — NeurIPS 2024 (mechanism paper)

Demonstrated that **constrained decoding distorts the model's token distribution**. Mechanism: when high-probability tokens are masked, renormalization amplifies differences and produces **syntactically correct but semantically less-natural outputs**.

This is the theoretical basis for why format tax exists at all.

## Documented failure modes

1. **Answer-before-reasoning schema ordering** — schemas with `answer` before `reasoning` force the model to commit before thinking. **Biggest single mitigation: put reasoning fields first.**
2. **Prompt-induced pre-generation loss** (Format Tax decomposition) — most degradation on reasoning tasks comes from the format-request prompt, not the decoder masking
3. **Distribution distortion from token masking** (Park et al) — renormalization after masking yields "syntactically correct but semantically less natural" content
4. **Parser/judge bias** — using an LLM judge to parse free-form answers can under-score the unstructured baseline (dottxt showed regex 61% vs LLM-judge 57% on same outputs)
5. **Format-content tradeoff on writing** — LaTeX format caused -15.7 pp on nemotron3-nano on WritingBench: model allocates capacity to TeX syntax instead of prose
6. **Hallucinated fields / truncation** — anecdotally reported, not rigorously measured

## VLM / Video-VLM evidence (SPARSE — the gap we fill)

**No published paper directly measures** the quality delta between free-form and JSON-schema-constrained output for VLMs as its primary finding. **Zero for video-VLMs.**

Adjacent evidence:
- **Quantized VLM studies** (LLaVA-1.5 4-bit) document structured-extraction failure modes (generic descriptions, hallucinated measurements) — but confounded with quantization
- **PathVLM-Eval** evaluates 60+ VLMs on histopathology but doesn't A/B test structured vs free-form
- **Visual grounding / grounded captioning** (Groma, MARINE, ICML 2025) shows that forcing coordinate/bbox emission slightly reduces hallucination at the cost of caption detail — the closest analog to "format tax" on a VLM
- **Video-LLMs** (LLaVA-Video, Qwen2.5-VL, VideoLLaMA, Gemini video): **nothing published on schema-constrained output quality**

**This gap is actionable**: the VLM comparison study would produce the **first direct free-form vs structured comparison** for Molmo 2 and Gemma 4, and the most rigorous test of Gemini's self-warning on video input specifically.

## Mitigation strategies (with effectiveness evidence)

| Strategy | Evidence | Effectiveness |
|---|---|---|
| **Reasoning-first field ordering** | Tam et al, dottxt, dataiku, JSONSchemaBench | **Single biggest lever** |
| Two-step decoupling (generate free-form, reformat in second pass) | Format Tax explicitly endorses | Recovers "most of the lost accuracy" |
| Schema-aware prompts (match few-shot to schema structure) | dottxt rebuttal | Significant — largely eliminates Tam's reported drops |
| Token healing (xgrammar/guidance) | Geng JSONSchemaBench | Modest, implementation-dependent |
| Flexible regex vs LLM-judge parsing | dottxt | 4+ pp difference on parser choice alone |
| Extended thinking / reasoning mode before schema emission | Format Tax frontier-model results | Near-zero tax when available |

## Implications for the VLM comparison study's smoke test

**What the literature tells us to expect**:

- Gemini 2.5 Pro / 3.1 Pro: near-zero delta (frontier closed-weight, extraction-shaped task)
- Gemma 4 26B/31B: 3-10 pp delta on reasoning-heavy axes (goal understanding, intent inference)
- Molmo 2-8B: 5-15 pp delta on reasoning-heavy axes
- **All three**: substantially mitigated if we use reasoning-first schema ordering

**What the literature tells us to measure**:

1. **Free-form vs JSON-schema on the same prompts** — give the schema in both conditions, avoid Tam's prompt-mismatch pitfall
2. **Both with and without a reasoning field first** — isolates the field-ordering effect (single biggest prior)
3. **Deterministic parsing of free-form baseline** — regex or structured parser, not an LLM judge (dottxt's 61% vs 57% warning)
4. **Report deltas separately by axis type** — extraction/classification axes vs multi-step visual reasoning axes. Literature strongly predicts task-type moderation.

**Concrete study revision**: the smoke test becomes a 2×2×3 matrix instead of 2×3 (5 clips × 3 models × 2 output formats ×2 schema orderings = 60 calls). Still affordable, produces much stronger data.

**Novel contribution**: framing the smoke test as "first public Format-Tax-style evaluation of open VLMs on video input" is defensible. Published Format Tax numbers are all text-only; published VLM structured output is absent.

## Papers worth ingesting as wiki sources

1. **Tam et al 2024** (arXiv:2408.02442, EMNLP 2024 Industry) — canonical "structured hurts" paper. Must-have.
2. **dottxt "Say What You Mean"** (blog.dottxt.ai) — methodology critique and replication. Pair with Tam.
3. **Geng et al JSONSchemaBench** (arXiv:2501.10868, ICLR 2025) — framework comparison with quality numbers. Directly relevant to vLLM xgrammar choice.
4. **"The Format Tax"** (arXiv:2604.03616, 2026) — most recent, most comprehensive, introduces prompt-cost vs decoder-cost decomposition.
5. **Park et al NeurIPS 2024** — mechanism paper on distribution distortion from grammar masking. Background, useful for future TurboQuant + structured-output interaction work.

## Sources

- [Let Me Speak Freely? arXiv:2408.02442](https://arxiv.org/abs/2408.02442)
- [EMNLP 2024 Industry listing](https://aclanthology.org/2024.emnlp-industry.91/)
- [dottxt rebuttal](https://blog.dottxt.ai/say-what-you-mean.html)
- [JSONSchemaBench arXiv:2501.10868](https://arxiv.org/abs/2501.10868)
- [JSONSchemaBench HTML](https://arxiv.org/html/2501.10868v3)
- [The Format Tax arXiv:2604.03616](https://arxiv.org/html/2604.03616)
- [OpenAI Structured Outputs launch](https://openai.com/index/introducing-structured-outputs-in-the-api/)
- [Aidan Cooper — Guide to Structured Outputs](https://www.aidancooper.co.uk/constrained-decoding/)
- [Dylan Castillo — Say What You Mean, Sometimes](https://dylancastillo.co/posts/say-what-you-mean-sometimes.html)
- [Does Object Grounding Reduce LVLM Hallucination](https://arxiv.org/html/2406.14492v1) (closest VLM analog)
- [Awesome LLM Constrained Decoding](https://github.com/Saibo-creator/Awesome-LLM-Constrained-Decoding)
