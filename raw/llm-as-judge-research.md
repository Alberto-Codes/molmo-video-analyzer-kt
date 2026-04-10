# LLM-as-judge methodology research

**Source**: research subagent, 2026-04-10. Literature review for the VLM comparison study's judge design.

## TL;DR

For a 100-judgment small-scale video-description comparison study using Gemini 2.5 Pro as primary judge:

1. **Judge bias taxonomy is settled** — position, verbosity, self-enhancement (Zheng et al 2023) + 9 more (CALM 2024). Well-quantified for GPT-4, Claude; **undercharacterized for Gemini 2.5 Pro**.
2. **Self-preference is the biggest defensibility risk**. Gemini judging Gemini = perplexity-driven familiarity effect (Wataoka et al 2410.21819). Non-negotiable mitigation: **secondary judge** (GPT-4o or Claude 4) on ≥20% subset.
3. **Temperature 0 is wrong** for judges. Empirical study (2506.13639) finds T=0.7-1.0 with **mean aggregation over 3 samples** beats greedy on human correlation (0.666 vs 0.635 Pearson, +8% on LLaMA-3.1).
4. **Reference answers are the biggest lever.** Providing a gold transcript per clip drops correlation by ~10 points if omitted.
5. **CoT and few-shot are overrated** when the rubric is already clean. Can skip both for cost reasons.
6. **Video-LLM judges are barely studied.** Only GPT-4o has been validated as reliable (Chen et al, ICLR 2025, arXiv:2503.05977). **Gemini video-judge reliability is an open research question.**

## Canonical literature

**Zheng et al 2023** ([arXiv:2306.05685](https://arxiv.org/abs/2306.05685)) — "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"
- Strong LLM judges (GPT-4) reach >80% agreement with human preferences on MT-Bench, matching human-human agreement
- Identifies the baseline bias taxonomy: **position bias**, **verbosity bias**, **self-enhancement bias**
- Released MT-Bench + 3K expert votes + 30K Chatbot Arena conversations

**G-Eval — Liu et al 2023** ([arXiv:2303.16634](https://arxiv.org/abs/2303.16634))
- Introduced the pattern: **auto-generated CoT evaluation steps + structured output**
- Reports ~85% human alignment on NLG tasks, beats GPTScore and traditional metrics
- Most production rubric-scoring stacks (Prometheus, DeepEval, Arize) descend from this

**Li et al 2024** ([arXiv:2411.15594](https://arxiv.org/abs/2411.15594)) — "A Survey on LLM-as-a-Judge"
- Most up-to-date taxonomy (as of Oct 2025 v6)
- Focuses on consistency, bias mitigation, benchmark design

**Wataoka et al 2024** ([arXiv:2410.21819](https://arxiv.org/abs/2410.21819)) — "Self-Preference Bias in LLM-as-a-Judge"
- **Critical for our study**: re-derives self-preference as a **perplexity effect** rather than identity recognition
- Mechanism: judges score their own low-perplexity text higher than humans do, regardless of quality
- **Implication**: self-preference likely transfers across same-family models (shared tokenizer + training distribution)
- Therefore Gemini 2.5 Pro judging Gemini 2.5 Flash and Gemini 3.1 Pro is a real risk, not a theoretical one

**CALM — Ye et al 2024** ([llm-judge-bias.github.io](https://llm-judge-bias.github.io/), ICLR 2025 OpenReview)
- Systematically quantifies **12 biases** across judge models
- Robustness rate on fact/alignment: GPT-4o 0.977/0.984, Claude-3.5 0.952/0.985, GPT-4-Turbo 0.915/0.969
- **Gemini not evaluated in CALM** — a gap for our methodology defense

**Empirical design-choices study** ([arXiv:2506.13639](https://arxiv.org/html/2506.13639v1), 2025)
- **Most actionable paper for rubric design** — has specific numbers for temperature, aggregation, CoT, rubric content
- **Greedy worse than sampling**: GPT-4o greedy 0.635 vs T=1.0 sampling 0.666 Pearson; LLaMA-3.1 0.593 → 0.641 (+8%)
- **Mean > median > majority vote** for score aggregation
- **CoT benefit is minimal** when rubric criteria are clear (0.664 vs 0.666)
- **Extreme-score descriptions** (1 and 5 only) match full rubric alignment — can skimp on middle bins
- **Reference answers are the biggest lever** — "excluding the reference answer leads to the greatest performance degradation"

**Video-LLM judges** ([arXiv:2503.05977](https://arxiv.org/abs/2503.05977), ICLR 2025) — "Is your video language model a reliable judge?"
- **Only GPT-4o** tested as a reliable video judge
- Weaker VLMs systematically overestimate
- Important caveat: **ensembling weak+strong video judges reduces accuracy** (opposite of intuition)
- **Gemini not tested** — open question

**Gemini 2.5 Pro as judge specifically**:
- **CodeJudgeBench** ([arXiv:2507.10535](https://arxiv.org/pdf/2507.10535)): Gemini-2.5-Pro and Claude-4-Sonnet achieve the highest scores on coding judge tasks. Thinking models dominate.
- **AHELM** ([arXiv:2508.21376](https://arxiv.org/pdf/2508.21376)): uses Gemini 2.5 Pro as stable judge for audio-language model eval.
- **SAGE 2025** (OpenReview): includes Gemini-2.5-Pro/Flash in judge robustness suite; ranks competitively with GPT-4o and Claude 4.
- **No published self-preference quantification for Gemini 2.5 Pro as of 2026-04-10**. This is our biggest literature gap.

## Bias taxonomy with magnitudes

| Bias | Magnitude in literature | Mitigation |
|---|---|---|
| **Length/verbosity** | Judges prefer longer responses **>90%** of the time at identical quality (Zheng et al, reproduced in CALM). RLHF-pretraining artifact. | Explicit "ignore length" instruction in prompt; length-normalize scores post-hoc; cap max output tokens across compared models |
| **Position bias** (pairwise) | GPT-3.5 picks first position ~50% of time; Claude-v1 ~70% (Zheng et al) | **Rotation**: score A-vs-B and B-vs-A, average. Ties resolved as ties. |
| **Self-preference / self-enhancement** | GPT-4 gives its own outputs 10-25% higher win rates (Zheng et al). Wataoka et al: the mechanism is perplexity / familiarity, not identity recognition. **Likely transfers across same-family models.** | **Secondary judge on 20%+ subset.** Non-negotiable for our study. |
| **Verbosity/confidence** | Judges reward confident tone; part of CALM's "authority" and "sentiment" biases | Prompt penalty for unhedged incorrect claims |
| **Rubric drift** | CALM's "fallacy oversight" and "distraction"; longer context → more drift | Short rubrics, structured JSON output, CoT with explicit reference-back per criterion |

## Calibration strategies (with numbers)

From arXiv:2506.13639:

- **Temperature**: Greedy 0.635 vs T=1.0 sampling 0.666 on GPT-4o (Pearson); LLaMA-3.1 0.593 → 0.641 (+8.1%). **Sampling beats greedy.** Counterintuitive but robust — variance across samples is informative.
- **Score aggregation**: mean (0.666) > median (0.648) > majority vote (0.647). Averaging captures "torn between 4 and 5" cases cleanly.
- **CoT**: minimal benefit when rubric is clear (0.664 vs 0.666). Safe to skip for cost.
- **Rubric content**: removing criteria descriptions drops correlation 0.666 → 0.591 (**biggest lever**). Extreme-score descriptions (1 and 5 only) match full rubric alignment.
- **Few-shot**: unstable; sensitive to label order and example count. Use sparingly or skip.
- **Reference answers**: excluding the reference answer leads to the greatest performance degradation. **This is the single biggest lever.** For our study: write a gold transcript per clip.

## Reliability checks for a 100-judgment study

Full protocol (test-retest + inter-rater + human calibration) is overkill at N=100. Minimum viable set in priority order:

1. **Test-retest at 10-20%**: rescore 10-20 (clip, model) judgments with same judge, different sampling. Report std dev per axis. Cheapest check, directly addresses non-determinism.
2. **Secondary judge inter-rater at ≥20%**: run GPT-4o or Claude 4 on ~20 (clip, model) pairs; compute Spearman ρ or Cohen weighted κ per axis. Target ρ ≥ 0.6. **Non-optional given the Gemini-judges-Gemini setup.**
3. **Human spot-check at 5-10%**: score ~10 clips manually on all 5 axes; report correlation with judge. Small enough to be feasible, large enough to catch rubric misalignment.
4. **Skip**: full 3+ judge cross-validation, extended human study, bootstrap CIs across multiple seeds (the 3-sample protocol gives us this for free).

For each axis, report mean ± within-judgment std ± between-judge std (on the 20% secondary-judge subset). Flag axes where ρ < 0.5 as "low-reliability; treat as descriptive not comparative."

## Single-shot rubric vs pairwise

Literature consensus (Eugene Yan; Zheng et al; evidently.ai):

- **Direct rubric scoring**: better for **objective** criteria — factuality, policy compliance, instruction-following. Maps to our axes (action accuracy, UI recognition, temporal grounding, hallucination are all objective-ish; only goal understanding is subjective).
- **Pairwise**: better for **subjective** criteria — tone, coherence, style. More stable human alignment on those dimensions.
- **Pairwise cost for 5 models**: C(5,2) = 10 pairs × 20 clips × position rotation = 400 judgments (4× our budget).

**Recommendation**: stick with **rubric-based 1-5 Likert** as primary. Optionally add a **single pairwise tiebreaker** ("overall, which response is best?") as insurance — lets us validate that the rubric aggregate agrees with holistic pairwise preference.

## Practical recommendations for our study

**Judge configuration**:
- Primary: Gemini 2.5 Pro, **temperature 0.7-1.0** (not 0), thinking mode on
- Secondary (reliability subset only): **GPT-4o or Claude 4 Sonnet** on ~20% sample
- Structured output: **JSON schema**, one integer per axis + one free-text `rationale` per axis

**Prompt design**:
- System prompt = rubric (axis definitions + extreme-score descriptions for 1 and 5)
- **Include reference transcript / gold description per clip** (biggest lever per 2506.13639)
- Explicit anti-bias instructions: "Ignore response length. Penalize confident incorrect claims. Score each axis independently."
- CoT: skip (minimal benefit, costs tokens)
- Few-shot: skip (unstable)
- Position/order randomization: present model outputs in randomized order; log the order for later position-bias analysis

**Scoring protocol**:
- Sample each judgment **3 times**, take the **mean**. 100 judgments × 3 = 300 API calls. Report std across 3 samples as per-judgment uncertainty.
- Test-retest is free from the 3-sample protocol — report mean std per axis across all 100 judgments.

**Reporting**:
- Per-axis: mean ± within-judgment std ± between-judge std (on the 20% secondary-judge subset)
- **Self-preference disclosure**: explicitly compare Gemini 2.5 Pro's mean score for Gemini Flash/3.1 Pro outputs vs GPT-4o's mean score for the same outputs. Any >0.3 point gap on 1-5 scale is suspicious.
- Spearman ρ between primary and secondary judge per axis
- CALM 12-bias checklist in appendix, marking which were mitigated

## Settled vs contested

**Settled**:
- Position and verbosity biases are real, quantified, well-replicated
- Rubric criteria > no criteria (≥7 point correlation drop without them)
- Reference answers materially improve alignment
- Strong closed models are competent judges for most text tasks (~80% human agreement)

**Contested / open**:
- Self-preference magnitude for non-GPT-4 models (**especially Gemini**) is under-quantified
- CoT benefits: Zheng/G-Eval say yes; 2506.13639 says negligible when rubric is good. Likely task-dependent.
- Temperature: older advice is T=0; recent empirical work favors T≥0.7 with averaging. Still not universally adopted.
- **Video judges**: only GPT-4o validated in peer-reviewed work. **Gemini 2.5 Pro as a video judge is essentially unstudied** — genuine limitation for our study to disclose.

## Sources

- [Zheng et al 2306.05685](https://arxiv.org/abs/2306.05685) — canonical LLM-as-judge
- [Liu et al 2303.16634](https://arxiv.org/abs/2303.16634) — G-Eval
- [Li et al 2411.15594](https://arxiv.org/abs/2411.15594) — Survey on LLM-as-a-Judge
- [Wataoka et al 2410.21819](https://arxiv.org/abs/2410.21819) — Self-preference bias as perplexity
- [Ye et al CALM](https://llm-judge-bias.github.io/) — 12-bias taxonomy
- [arXiv:2506.13639](https://arxiv.org/html/2506.13639v1) — Empirical design choices
- [Chen et al 2503.05977](https://arxiv.org/abs/2503.05977) — Video-LLM judge reliability
- [CodeJudgeBench 2507.10535](https://arxiv.org/pdf/2507.10535)
- [AHELM 2508.21376](https://arxiv.org/pdf/2508.21376)
- [Eugene Yan blog](https://eugeneyan.com/writing/llm-evaluators/)
- [Cameron Wolfe blog](https://cameronrwolfe.substack.com/p/llm-as-a-judge)
