---
title: "LLM-as-judge methodology for VLM evaluation"
type: concept
tags: [llm-as-judge, evaluation, bias, calibration, gemini, methodology]
created: 2026-04-10
updated: 2026-04-10
first_pass_used: 2026-04-10
sources: [llm-as-judge-research]
---

# LLM-as-judge methodology

**How to use an LLM to score VLM outputs defensibly.** This concept page grounds the [VLM computer-use study](../studies/vlm-computer-use-comparison.md)'s evaluation design in the published literature, identifies the biggest defensibility risks, and specifies the protocol the study should follow.

> **First-pass operational findings (2026-04-10)** — things the first judge run taught us that aren't in the literature:
>
> 1. **Gemini 2.5 Pro rejects `thinking_budget=0`.** Returns `400 INVALID_ARGUMENT: "The model does not support setting thinking_budget to 0."`. **Use `thinking_budget=-1` (dynamic thinking).** This is mandatory for Pro variants and the script must set it explicitly.
> 2. **`max_output_tokens=2500` is not enough** for a structured-JSON judge rubric with 5 axes + rationales + dynamic thinking. Thinking tokens eat the budget before the rationale completes, producing `JSONDecodeError: Unterminated string` on ~50% of responses. **Bump to 5000** and the truncation vanishes.
> 3. **Rate limits matter.** Vertex AI Gemini 2.5 Pro rate-limited us around 8 concurrent workers × sustained throughput. Add **exponential backoff on 429 `RESOURCE_EXHAUSTED`**, base 8s × 2^attempt, 4 attempts. Without retries ~10% of calls fail intermittently.
> 4. **Resume mode is essential.** Any first-pass judge run will have partial / failed rows due to the above. Design the script to load an existing judge parquet, skip rows with `n_samples == N_SAMPLES`, and merge newly-scored rows back into the same file. `scripts/run_judge.py --resume-from` is the reference implementation.
> 5. **The 5-axis rubric is simpler than the literature recommended.** The original study plan used ARGUS + VideoGUI hierarchical + GUI-World similarity; the first pass simplified to `application_recognition / text_reading / action_accuracy / task_understanding / hallucination_absence + overall + key_failure`. This was a pragmatic descope for pod-cost reasons. Known weaknesses: **`application_recognition` is saturated** (3.98-4.96 across all 5 models, doesn't discriminate), and `action_accuracy` conflates action type + order + timing into one holistic call (should split in a V2).
> 6. **Pro's own thinking tokens are hidden from `candidates_token_count`.** On Pro variants, the reported completion_tokens is ONLY the text output — the thinking tokens count separately and are invisible from the usage metadata. Budget accordingly; don't expect `completion_tokens` to predict how much output you'll get.

## Why LLM-as-judge at all

For open-ended VLM outputs ("describe what the user is doing in this video"), traditional metrics fail:

- **BLEU / ROUGE / CIDEr**: n-gram overlap with a reference. Doesn't catch semantic equivalence, doesn't penalize hallucination, doesn't understand temporal ordering.
- **Exact match**: impossible for free-form descriptions
- **Human rating**: gold standard but expensive and slow. Not feasible at 100+ (clip, model) judgments.
- **LLM-as-judge**: middle ground. Strong LLM judges reach ~80% human agreement on MT-Bench and Chatbot Arena ([Zheng et al 2023](https://arxiv.org/abs/2306.05685)), which is roughly human-human agreement on those tasks.

**Consensus in the literature**: LLM-as-judge is the right tool for open-ended VLM comparison at this scale, **if you control for its known biases**.

> **Note (2026-04-11) — the [capability-ceiling pass 2](../studies/vlm-computer-use-capability-ceiling.md) surfaced a bias the standard taxonomy doesn't cover**: our 5-axis rubric apparently rewards *confident inference* over *grounded refusal to infer*. On Gemini 2.5 Pro task 12, a prompt that explicitly said "don't speculate beyond visual evidence" made Pro's score drop from 5.0 → 1.0 on both `task_understanding` and `action_accuracy` — the literal grounding was better but the judge-recognized "useful" output was worse. This is a form of **rubric-induced speculation bias** distinct from the Zheng / Wataoka / CALM taxonomies. **The tool to separate "judge bias" from "prompt specificity" is [gepa-adk](../entities/gepa-adk.md)**: evolve candidate prompts against the same judge as critic, and if the evolved prompts still can't beat the first-pass generic, the rubric itself is the ceiling. Pre-registered as pass 3 (G1-G4) in the capability-ceiling study. Until pass 3 runs, we can't distinguish "our prompts were bad" from "the rubric is the ceiling".

## Bias taxonomy (what goes wrong, and how much)

Zheng et al 2023 identified the baseline bias taxonomy. CALM (Ye et al 2024) extended it to 12 biases. The three that matter most for our study:

### 1. Self-preference / self-enhancement bias

**The biggest risk for this study.** Our judge is Gemini 2.5 Pro, and two of our test models are Gemini 2.5 Flash and Gemini 3.1 Pro. Self-preference is the classic concern: does the judge favor outputs from the same model family?

**What the literature says**:

- **Zheng et al 2023**: GPT-4 gives its own outputs **10-25% higher win rates** than blind humans would
- **Wataoka et al 2024** ([arXiv:2410.21819](https://arxiv.org/abs/2410.21819)): re-derives self-preference as a **perplexity / familiarity effect**, not identity recognition. Mechanism: judges score their own low-perplexity text higher than humans do, regardless of quality.
- **Critical implication**: since the mechanism is perplexity-driven familiarity, **self-preference likely transfers across same-family models** (shared tokenizer, shared training distribution). Gemini 2.5 Pro judging Gemini 2.5 Flash is functionally the same problem as GPT-4 judging GPT-4.
- **Quantification for Gemini specifically**: **no published numbers as of 2026-04-10.** CALM's 12-bias study excluded Gemini. SAGE 2025 includes Gemini-2.5-Pro/Flash in its robustness suite but doesn't separate a self-preference number.

**Mitigation for our study**: **Secondary judge on ≥20% subset.** Run GPT-4o (or Claude 4 Sonnet) on 20% of the (clip, model) pairs and compute Spearman ρ with the Gemini primary judge. Any >0.3-point gap specifically on Gemini-family model outputs is suspicious. **This is non-negotiable** given the in-family judging setup.

### 2. Verbosity / length bias

**What the literature says**:

- Judges prefer longer responses **>90% of the time** at identical quality ([Zheng et al](https://arxiv.org/abs/2306.05685), reproduced in CALM)
- Likely an RLHF artifact — rewards models that look "thorough" regardless of actual correctness

**Mitigation**:
- Explicit "ignore length; penalize verbosity when it doesn't add information" instruction in the judge prompt
- **Cap max output tokens across compared models** so no model has a length advantage
- Length-normalize scores post-hoc if verbosity asymmetries are detected

### 3. Position bias (pairwise only)

**What the literature says**:

- GPT-3.5 picks the first position ~50% of the time in pairwise comparison; Claude-v1 ~70% ([Zheng et al](https://arxiv.org/abs/2306.05685))
- Applies to pairwise judging ("which is better, A or B?"), less so to absolute rubric scoring

**Mitigation**: **not applicable** to our study since we use absolute 1-5 Likert scoring per axis, not pairwise comparison. Flag for any future pairwise extension.

### Other biases (from CALM, less critical for us)

- **Authority bias** — judges reward confident tone
- **Sentiment bias** — positive framing scored higher than negative
- **Distraction / fallacy oversight** — long context causes drift from rubric criteria
- **Format bias** — bulleted lists vs prose scored differently
- **Rubric drift** — judge wanders from specified criteria over long batches

Mitigations covered in the protocol section below.

## Calibration strategies (with numbers)

From the empirical design-choices study ([arXiv:2506.13639](https://arxiv.org/html/2506.13639v1), 2025) — the most actionable paper for our rubric design:

### Temperature: SAMPLING beats greedy

| Judge | Greedy (T=0) | Sampling (T=1.0) |
|---|---:|---:|
| GPT-4o | 0.635 Pearson | **0.666 Pearson (+0.031)** |
| LLaMA-3.1 | 0.593 | **0.641 (+0.048)** |

**Counterintuitive but robust**: variance across samples is informative for reaching a stable score. Our study's methodology page previously specified `temperature=0` — **that was wrong.** Should be T=0.7-1.0 with mean aggregation.

### Aggregation across multiple samples: mean > median > majority vote

Mean (0.666) > median (0.648) > majority vote (0.647) for Pearson correlation with human scores. Averaging captures "torn between 4 and 5" cases cleanly.

**For our study**: sample each judgment **3 times**, take the mean, report std across the 3 samples as per-judgment uncertainty.

### CoT: minimal benefit when rubric is clear

CoT prompting: 0.664 vs 0.666 without. **Safe to skip** for cost reasons. Keep CoT only if rubric is ambiguous.

**For our study**: no CoT. Structured rationale field in the JSON output substitutes for explicit CoT without the token overhead.

### Rubric content: biggest lever is extreme-score descriptions

Removing rubric criteria descriptions drops correlation 0.666 → 0.591 — **nearly a 10-point drop**. This is the single biggest calibration lever.

**But**: describing only the extreme scores (1 and 5) matches full rubric alignment. Can skimp on middle-bin descriptions without loss.

**For our study**: rubric goes in the system prompt with explicit 1-score and 5-score descriptions per axis. Middle bins (2, 3, 4) interpolated.

### Few-shot: unstable, skip

Few-shot examples are sensitive to label order and example count. Use sparingly or skip.

**For our study**: no few-shot. Rubric descriptions + reference transcripts are the anchors.

### Reference answers: the other biggest lever

"Excluding the reference answer leads to the greatest performance degradation." A gold transcript per evaluation item is the strongest calibration lever after the rubric itself.

**For our study**: use the psai dataset's reasoning steps as the reference. They describe what the user actually did at each step. Feed these into the judge prompt as the ground truth the model's description should match.

## Reliability check protocol for a 100-judgment study

Full protocol (test-retest + inter-rater + human calibration) is overkill at N=100. Minimum viable set in priority order:

### 1. Test-retest (free from the 3-sample protocol)

Sampling each judgment 3 times gives us the std across 3 samples for every (clip, model, axis) cell. Report:
- Mean std per axis across all 100 judgments
- Flag axes where mean std > 0.5 on the 1-5 scale as "noisy"

No extra cost beyond the 3-sample protocol.

### 2. Secondary judge inter-rater at ≥20%

**Non-negotiable** given self-preference risk. Run GPT-4o or Claude 4 Sonnet on ~20 (clip, model) pairs. Compute:
- **Spearman ρ per axis** (ranking correlation) — target ≥ 0.6
- **Cohen weighted κ per axis** (agreement with interval tolerance) — target ≥ 0.5
- **Critical comparison**: for Gemini-family target models specifically, does GPT-4o/Claude score them within 0.3 points of Gemini 2.5 Pro's scores? Any larger gap is evidence of self-preference bias.

### 3. Human spot-check at 5-10%

Score ~10 (clip, model) pairs manually yourself (or with a collaborator). Compute correlation with the Gemini judge. Purpose: catch catastrophic rubric misalignment that the secondary judge might also miss.

### 4. Skip

- Full 3+ judge cross-validation (overkill at N=100)
- Extended human study (not feasible)
- Bootstrap CIs across multiple seeds (the 3-sample protocol gives us this for free)

## Single-shot rubric vs pairwise

**Literature consensus** ([Zheng et al](https://arxiv.org/abs/2306.05685); Eugene Yan; evidently.ai):

- **Direct rubric scoring** — better for **objective** criteria (factuality, instruction-following). Maps to 4 of our 5 axes (action accuracy, UI recognition, temporal grounding, hallucination are all objective-ish).
- **Pairwise comparison** — better for **subjective** criteria (tone, coherence, style). More stable human alignment on those dimensions.
- **Pairwise cost** for 5 models: C(5,2) = 10 pairs × 20 clips × position rotation = 400 judgments (4× our budget)

**Recommendation for the study**: stick with **rubric-based 1-5 Likert** as primary. Optionally add a **single pairwise tiebreaker** ("overall, which response is best?") as insurance — lets us validate that the rubric aggregate agrees with holistic pairwise preference.

## The judge prompt — protocol summary

**System prompt** includes:
- The rubric: axis definitions + explicit 1-score and 5-score descriptions per axis
- Anti-bias instructions: "Ignore response length. Penalize confident incorrect claims. Score each axis independently."
- Output format: JSON schema with integer score per axis + free-text rationale per axis

**User prompt** includes:
- The reference transcript for this clip (psai reasoning steps)
- The model's description
- (Optional) the clip itself — Gemini 2.5 Pro can see video, so we could include it for grounding; not all judges can

**Judge config**:
- Model: Gemini 2.5 Pro (primary), GPT-4o or Claude 4 Sonnet (secondary on 20% subset)
- Temperature: **0.7-1.0** (NOT 0)
- Thinking mode: on
- Structured output: JSON schema
- Samples per judgment: **3** (for test-retest via std aggregation)
- Aggregation: **mean** (not median, not majority)
- Position randomization: present model outputs in randomized order per clip; log the order

**Total API calls**:
- Primary: 100 judgments × 3 samples = 300 calls
- Secondary: 20 judgments × 1 sample = 20 calls
- Human spot-check: 10 judgments, 0 calls

## What's settled vs contested in the literature

**Settled**:
- Position and verbosity biases are real and well-quantified across multiple replications
- Rubric criteria > no criteria (~10-point correlation drop without them)
- Reference answers materially improve alignment
- Strong closed models (GPT-4o, Claude 4, Gemini 2.5 Pro) are competent judges for most text tasks at ~80% human agreement

**Contested / open**:
- **Self-preference magnitude for Gemini** — no published quantification
- **CoT benefits** — Zheng/G-Eval say yes; arXiv:2506.13639 says negligible when rubric is clear. Task-dependent.
- **Temperature** — older advice is T=0; recent empirical work favors T≥0.7 with averaging. Not universally adopted.
- **Video judges** — only GPT-4o validated as reliable in peer review ([arXiv:2503.05977](https://arxiv.org/abs/2503.05977), ICLR 2025). **Gemini 2.5 Pro as a video judge is essentially unstudied in peer-reviewed literature** — a genuine limitation our study should disclose.

## Video-specific concerns

Video evaluation has additional pitfalls beyond text judging:

- **Temporal hallucination** — standard captioning metrics don't catch order errors. ARGUS ([ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Rawal_ARGUS_Hallucination_and_Omission_Evaluation_in_Video-LLMs_ICCV_2025_paper.pdf)) introduces a DP-based temporal ordering penalty — the most rigorous approach published. See [computer-use evaluation benchmarks concept](computer-use-evaluation-benchmarks.md).
- **Judge can't see the video** — if the judge is text-only (GPT-4, Claude 4), it only sees the model's description and the reference transcript. This is equivalent to asking the judge to score based on reference-output overlap, which is what our setup effectively does. Gemini 2.5 Pro can see video directly, so we could feed the clip to the judge — this is a design choice worth exploring in a follow-up.
- **Multimodal judge reliability** — Chen et al's ICLR 2025 finding that only GPT-4o is a reliable video judge is a warning. Our choice of Gemini 2.5 Pro as a video-capable judge is a bet that unstudied ≠ unreliable.

## Connections

### Sources
- [LLM-as-judge research notes](../../raw/llm-as-judge-research.md) — full extraction with paper citations and numerical findings

### Concepts
- [Computer-use evaluation benchmarks](computer-use-evaluation-benchmarks.md) — ARGUS, GUI-World, VideoGUI and what we borrow from each

### Studies
- [VLM computer-use comparison study (first pass)](../studies/vlm-computer-use-comparison.md) — uses this concept page to justify judge selection and protocol
- [VLM computer-use capability ceiling (pass 2)](../studies/vlm-computer-use-capability-ceiling.md) — reuses the same judge rubric unchanged; pass-2 negative result surfaced the rubric-induced speculation bias documented above

### Tools / related entities
- **[gepa-adk](../entities/gepa-adk.md)** — Alberto's evolutionary prompt optimizer, built on Google ADK. The designated tool for pass-3 of the capability-ceiling study: evolves candidate target prompts against the same Gemini 2.5 Pro rubric as the critic, and uses the score trajectory to distinguish "our hand-written prompts were bad" from "the rubric is the ceiling". Critic is wired as an `LlmAgent` with a Pydantic `output_schema` — maps directly to our existing `JUDGE_SCHEMA` in `scripts/run_judge.py`.

### Key papers (flagged for potential standalone source pages)
- **Zheng et al 2023** — arXiv:2306.05685 — canonical LLM-as-judge paper
- **Wataoka et al 2024** — arXiv:2410.21819 — self-preference as perplexity
- **arXiv:2506.13639 2025** — empirical design choices (temperature, aggregation, CoT)
- **Chen et al 2025** — arXiv:2503.05977 — video-LLM judge reliability (ICLR 2025)
- **CALM** — [llm-judge-bias.github.io](https://llm-judge-bias.github.io/) — 12-bias taxonomy
- **G-Eval** — arXiv:2303.16634 — canonical auto-CoT + structured-output pattern

## Open questions

1. **What is Gemini 2.5 Pro's self-preference magnitude on Gemini 2.5 Flash outputs?** No published number. Our study will produce the first data point if we implement the secondary-judge reliability check properly.
2. **Does Gemini 2.5 Pro's thinking mode improve judge calibration?** CodeJudgeBench suggests yes for coding; not tested for video judgment.
3. **Can the judge see the video directly?** Gemini 2.5 Pro is video-capable. Including the clip in the judge prompt vs asking it to score based on the description alone is a methodological choice. The study's current design withholds the video from the judge (cheaper, avoids giving the judge privileged information).
4. **Is our reference transcript (psai reasoning steps) good enough as a gold standard?** If the dataset's reasoning steps are sparse or inaccurate, the judge has a weak anchor. Worth spot-checking on a few clips before committing.
