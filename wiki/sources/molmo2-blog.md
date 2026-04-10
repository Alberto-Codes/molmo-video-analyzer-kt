---
title: "Molmo 2 release blog post"
type: source
tags: [molmo2, ai2, blog, announcement, video-tracking, gemini-comparison]
created: 2026-04-10
updated: 2026-04-10
source_type: blog
authors: [Allen Institute for AI (Ai2)]
date: 2026
url: https://allenai.org/blog/molmo2
raw: ../../raw/molmo2-hf-card.md
---

# Molmo 2 release blog post

**Fetched 2026-04-10**. The official Ai2 release announcement for Molmo 2. Contains claims not in the HF model cards, especially around video tracking and human-preference comparisons.

## Variants released (per blog)

1. **Molmo 2-8B** — Qwen 3 backbone; "best overall model for video grounding and QA"
2. **Molmo 2-4B** — Qwen 3 backbone; "nearly identical performance" to 8B
3. **Molmo 2-O-7B** — Olmo backbone; "fully open end-to-end model flow"
4. **Specialized pointing/tracking variants** — names not specified in the blog

## Headline claims (exact wording)

- **Video tracking**: "outperforms both open-weight VLM baselines" and **"beats proprietary systems like Gemini 3 Pro by a wide margin"**
- **Image QA (11-benchmark average)**: 8B "leads all open-weight models" and lands "just behind GPT-5 and GPT-5 mini"
- **Short-video QA**: 8B posts "the best open-weight score"
- **Human preference**: 8B "leads our open-weight human preference evaluation" and **"outperforms GPT-5 and Claude Sonnet 4.5"**
- **Long-video QA**: "larger proprietary systems maintain a clear lead"

## Training data scale

- **9.19M videos** in training corpus (vs 72.5M for Meta's PerceptionLM)
- **Nine new datasets** created specifically for Molmo 2
- **Molmo2-Cap**: 431,000 clip-level captions across 100,000+ unique videos
- All data published in the [Molmo 2 Data Collection](https://huggingface.co/collections/allenai/molmo2-data)

## Claimed use cases

The blog emphasizes **grounded outputs** enabling:
- Counting-by-pointing
- Multi-object tracking
- Dense video captioning
- Anomaly detection

## What's NOT in the blog

- Specific numerical scores from the comparison claims (they appear in charts that weren't extracted)
- Token cost per frame
- Maximum video length limits
- SigLIP 2 configuration details beyond the name
- Benchmarks on **computer-use video specifically** — the "video tracking" claim is general video, not screen recordings

## Why this matters to the study

The **"beats Gemini 3 Pro on video tracking"** claim is the single most consequential statement for this study. It's:
- **Falsifiable** on computer-use video (our target domain)
- **Testable** with the same inputs across both models
- **Load-bearing** for Ai2's open-vs-closed positioning
- **Possibly domain-specific**: if it holds on sports video but not screen recordings, that's a finding worth publishing

If the claim holds: Molmo 2 is the default open choice for any computer-use perception pipeline.
If the claim fails on screen recordings: understanding *why* (training distribution? UI vocabulary? temporal reasoning?) is itself a research contribution.

## Naming — RESOLVED

**Gemini 3 Pro and Gemini 3.1 Pro are distinct, sequential models.** Gemini 3 Pro (the target of this claim) was a preview on Vertex AI, **discontinued on 2026-03-26**. Gemini 3.1 Pro is the successor, released 2026-02-19, with different strengths (much stronger on reasoning, unchanged on video per published benchmarks).

Confirmed via two sources:
1. The [Molmo 2 paper (arXiv:2601.10611)](molmo2-paper.md) uses the literal string "Gemini 3 Pro" with citation [45]. Exact video tracking numbers are on the paper source page.
2. Vertex AI docs list Gemini 3 Pro and Gemini 3.1 Pro as separate SKUs with separate pricing and deprecation timelines — see [Gemini entity](../entities/gemini.md) for the full family breakdown.

**Consequence for the study**: the Molmo 2 claim is **non-reproducible** in 2026-Q2 because the target model is gone. The [VLM computer-use study](../studies/vlm-computer-use-comparison.md) pivots from "reproduce Ai2's claim" to "compare Molmo 2 to the CURRENT Gemini frontier on computer-use video specifically".

## Connections

- [Molmo 2 entity page](../entities/molmo-2.md)
- [Molmo 2 HF cards source](molmo2-hf-card.md)
- [Gemini entity page](../entities/gemini.md) — the baseline the claim is made against
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — methodology draft; acknowledges the Gemini 3 Pro target is discontinued and pivots to testing Molmo 2 against the current Gemini frontier on computer-use specifically
