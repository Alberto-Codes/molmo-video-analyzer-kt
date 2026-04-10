---
title: "Computer-use evaluation benchmarks landscape"
type: concept
tags: [benchmarks, evaluation, gui-world, argus, videogui, computer-use, vlm-eval]
created: 2026-04-10
updated: 2026-04-10
sources: [computer-use-eval-benchmarks-research]
---

# Computer-use evaluation benchmarks landscape

**Existing benchmarks for evaluating VLMs on computer-use / GUI / screen-understanding tasks, and which scoring methodologies we can borrow.** This page grounds the [VLM computer-use study](../studies/vlm-computer-use-comparison.md)'s evaluation protocol in established work rather than inventing a custom rubric ad hoc.

## TL;DR — three findings that change the study

1. **GUI-World** (ICLR 2025, [arXiv:2406.10819](https://arxiv.org/abs/2406.10819)) is **the closest published analog to our study**. Video-native, GUI-specific, 12,000+ videos, open-ended description as a first-class subtask, LLM-judge 1-5 scoring against published golden answers. We should consider using its protocol directly.
2. **ARGUS** (ICCV 2025, Rawal et al) is the best published framework for **dense video caption evaluation specifically**. Not GUI-specific but transferable. **91.26% human agreement.** Adopt its hallucination + omission + temporal-ordering methodology.
3. **VideoGUI** (NeurIPS 2024) provides a cleaner hierarchical decomposition than our 5-axis rubric: high-level (goal) / mid-level (action narration) / atomic (UI element). Maps our axes onto better structure.

**Recommendation**: rewrite the study's evaluation methodology to adopt ARGUS-style scoring + GUI-World's captioning protocol + VideoGUI's hierarchical axes. Our ad-hoc 5-axis rubric should either be replaced or explicitly grounded in these established protocols.

## The three top-tier borrowings

### ⭐ GUI-World (ICLR 2025) — video-native GUI benchmark

**Paper**: [arXiv:2406.10819](https://arxiv.org/abs/2406.10819) | **Code**: [github.com/Dongping-Chen/GUI-World](https://github.com/Dongping-Chen/GUI-World)

**Task**: 12,000+ GUI videos across Android, iOS, desktop software, websites, multi-windows, XR. Eight question types in three formats: free-form QA, multiple-choice QA (MCQA), multi-round conversation.

**Subtasks that match our use case**:
- **Detailed Captioning** — describe what happened in this video (concise)
- **Summarized Captioning** — describe what happened (high-level summary)
- Static content retrieval
- Dynamic content reasoning
- Round-1 conversation
- Round-2 conversation

**Scoring**:
- MCQA: plain accuracy
- **Free-form and conversation**: LLM-as-judge on **1-5 scale** measuring similarity to a pre-written "golden answer". GPT-4 is the original judge.

**Why it matters for our study**: GUI-World is literally the task we're trying to do. Video input, GUI domain, open-ended description output, LLM-judge scoring against golden answers. If psai clips are compatible with GUI-World's question types, we can mirror its protocol directly.

**Borrow**:
- **Detailed vs Summarized captioning split** — run each model at both granularities and score separately. Gives us two data points per (clip, model) for free.
- **1-5 similarity-to-golden-answer scoring** as a simpler sanity-check metric alongside ARGUS (below)
- **6-scenario breakdown** (web / software / mobile / multi-window / XR / other) as a precedent for bucketing our results by UI surface type (we'd use browser vs desktop)

### ⭐ ARGUS (ICCV 2025) — dense video captioning eval framework

**Paper**: [ICCV 2025 open access PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Rawal_ARGUS_Hallucination_and_Omission_Evaluation_in_Video-LLMs_ICCV_2025_paper.pdf)
**Site**: [ruchitrawal.github.io/argus](https://ruchitrawal.github.io/argus)
**Artifacts**: [tomg-group-umd/argus](https://huggingface.co/tomg-group-umd/argus) on HuggingFace

**Task**: dense video captioning. Model emits ~19 sentences describing a video; framework evaluates each sentence.

**Metric**: two costs normalized to [0, 100]:

- **ArgusCost-H (hallucination)**: GPT-4o judges each generated sentence against human reference sentences via NLI. Each sentence classified by:
  - **Type**: SUM (summary) / VD (visual description) / DA (dynamic action)
  - **Verdict**: EN (entailed) / CON (contradicted) / UD (undetermined)
  - Non-entailed sentences incur cost
- **ArgusCost-O (omission)**: same NLI in reverse — are reference sentences entailed by the model output? **Measures what the model missed.** Our current rubric doesn't measure this at all.
- **Temporal misordering penalty**: for dynamic actions, uses dynamic programming `D(i,j) = C_{i,j} + min_k{D(i-1,k) + π(A_{i-1,k},j)}` with λ=0.1, penalizing sentences whose order contradicts the reference

**Validation**: **91.26% agreement with human judges** — among the highest reported for any video caption eval framework.

**Why it matters for our study**: ARGUS is the most rigorous published methodology for scoring video descriptions. It's not GUI-specific, but the protocol is transferable, and three things it does are directly relevant:

1. **Separates hallucination from omission.** Our current 5-axis rubric conflates "said something false" with "missed something true" into a single "hallucination" score. ARGUS separates them cleanly. We should add **omission as a 6th axis**.
2. **Handles temporal ordering rigorously.** Our current "temporal grounding" axis is a free-text judge score. ARGUS's DP-based ordering penalty is a quantitative, reproducible alternative.
3. **Type classification (SUM / VD / DA)** lets us apply different scoring stringency to different sentence types — summary statements get leniency, dynamic action claims get temporal penalties.

**Borrow**:
- **ArgusCost-H (NLI-based hallucination scoring)** replaces our free-text hallucination axis
- **ArgusCost-O (NLI-based omission scoring)** adds a 6th axis we're missing
- **DP temporal-ordering penalty** replaces our subjective temporal-grounding scoring
- **SUM / VD / DA type classification** for per-sentence bucketed stringency

**Caveat**: ARGUS requires human reference captions. Our psai dataset has "reasoning steps" that may or may not be dense enough to serve as ARGUS references. Worth verifying on a pilot before committing.

### ⭐ VideoGUI (NeurIPS 2024) — hierarchical GUI video decomposition

**Code**: [github.com/showlab/videogui](https://github.com/showlab/videogui)

**Task**: 86 full tasks averaging 22.7 actions + 463 subtasks, sourced from instructional videos for professional software (Photoshop, Premiere, Stable Diffusion WebUI).

**Hierarchical eval at three levels**:

1. **High-level planning** — reconstruct procedural subtasks from visual conditions (no language description given). Maps to our **"goal understanding"** axis.
2. **Mid-level planning** — **generate action narrations from screenshot + goal** (essentially video-frame captioning for GUI actions). Maps to our **"action accuracy"** axis.
3. **Atomic action execution** — click/drag/type/scroll on specific elements. Maps to our **"UI element recognition"** axis.

**Metrics**: per-level custom (click accuracy, drag accuracy, typing F1, scroll direction accuracy at the atomic level). Mid-level narration scored against annotated reference narrations — likely BLEU/ROUGE/LLM-judge but exact eval code was marked "TODO" in the repo at check time.

**Why it matters**: the three-level hierarchy is **cleaner than our flat 5-axis rubric** and gives us a natural way to report per-level scores rather than one average. Reviewers and readers find hierarchical decomposition more interpretable.

**Borrow**: the **high / mid / atomic** structure as the backbone of our rubric, with ARGUS providing the actual scoring inside each level:

| VideoGUI level | Our study axis | Scoring via |
|---|---|---|
| High-level planning | Goal understanding | ArgusCost-H on SUM sentences |
| Mid-level planning | Action accuracy + temporal grounding | ArgusCost-H on DA sentences + DP temporal penalty |
| Atomic action execution | UI element recognition | ArgusCost-H on VD sentences (visual descriptions) |
| (Orthogonal) | Hallucination + Omission | ArgusCost-H + ArgusCost-O aggregate |

**Caveat**: verify VideoGUI's eval code has been released before planning to use it directly. The repo README said "Upload the Evaluation code and metric implementation" as an outstanding TODO at the last check.

## Other benchmarks surveyed (ranked by relevance)

### High relevance (would borrow from in a second pass)

- **WebVoyager** (ACL 2024, [arXiv:2401.13919](https://arxiv.org/abs/2401.13919)) — GPT-4V as autograder with 85.3% human agreement. The **85.3% agreement rate** is the number to beat when validating our own judge. The "judge sees screenshots + response" pattern is adaptable if we want to let the judge see video directly.
- **Mind2Web** (NeurIPS 2023) — three-axis decomposition (Ele.Acc / Op.F1 / Step-SR) is a clean precedent for what/how/combined splits. Static screenshots, not video.

### Low relevance (disqualified as primary but useful as context)

- **ScreenSpot / SeeClick** — point-in-box click accuracy. Single screenshot, not video. Scores a coordinate not a description.
- **WebArena / VisualWebArena** — live browser task completion, execution-based functional correctness. Not perception-focused.
- **OSWorld** — live VM task completion, custom per-task Python verifiers. The **"brittle string matching inflates scores"** finding from WebArena-Verified is a warning worth heeding in our judge design.
- **UI-Vision** (ICML 2025) — static images only. Three tasks (Element Grounding / Layout Grounding / Action Prediction) are a clean decomposition but not video-native. Already identified as a companion still-image study candidate.
- **ScreenAgent** — no formal quantitative metric published. Qualitative only. Not usable as a reference.
- **AndroidWorld / Android in the Wild** — Android-specific, execution-based. 14%-distance click tolerance is a precedent for fuzzy matching.
- **WindowsAgentArena** — Windows-specific, execution-based. Same story as OSWorld.
- **CRAB** (Camel-AI 2024) — cross-environment, **graph-based partial credit** via DAG of subgoal state-checks. Not applicable to video description but the partial-credit concept is a principled alternative to binary task success.

## Which benchmarks could we use DIRECTLY?

The strongest options for adopting a benchmark wholesale rather than borrowing pieces:

### Option 1: GUI-World, directly

If psai videos are compatible with GUI-World's question types, we can literally run GUI-World's MCQA + free-form eval on our videos with minimal modification. Video-native, GUI-specific, golden answers, published judge prompt.

**Only caveat**: we'd need to author golden answers for psai specifically. GUI-World's native dataset doesn't overlap with ours. Writing golden answers for 20 clips is a ~2-hour manual task, not a blocker.

### Option 2: ARGUS, directly

If we can write reference captions for psai videos (either manually or by prompting Gemini 2.5 Pro to convert the psai reasoning steps into dense sentence-level captions), ARGUS evaluation runs out-of-the-box.

**Strongest recommendation**: run **both** ARGUS and our current 5-axis rubric on the same small pilot (5 clips), correlate the scores per axis, and if ARGUS tracks what we care about, drop the custom rubric entirely. This is the cheapest way to validate whether ARGUS is worth the adoption cost.

### Option 3: VideoGUI, directly

Viable if we can get psai videos annotated at the three levels (high-level goal / mid-level narration / atomic element).

**Blocker**: verify VideoGUI's eval code has been released. If it's still "TODO" in the repo, we can't use the framework directly and would have to reimplement the hierarchy ourselves.

## Common pitfalls (reviewer complaints to avoid)

From the literature survey, these are the complaints reviewers raise against computer-use evaluation methodology:

1. **Brittle string matching inflates scores.** WebArena-Verified reported 1.4-5.2pp score inflation and 11.3pp false-negative reduction after fixing this. If we use any substring check in a judge prompt, reviewers will flag it. Use type-aware exact match or semantic normalization.
2. **Binary task success hides partial credit.** CRAB's graph evaluator and OSWorld's per-task getters were responses to this. Our 1-5 Likert rubric already avoids this — keep it.
3. **LLM-judge inconsistency.** WebVoyager reports 85.3% agreement and κ ≈ 0.70 human-human. Any custom judge below ~80% human agreement will be criticized. Provide in-context examples in the judge prompt.
4. **Temporal hallucination is under-measured.** ARGUS exists because standard captioning metrics (BLEU/CIDEr) don't catch order errors. If we claim to measure "temporal grounding" we need an ordering-aware metric like ARGUS's DP penalty — reviewers will ask.
5. **"Factuality" conflates multiple errors.** ARGUS explicitly separates hallucination (said something false) from omission (missed something true). Many rubrics collapse these; reviewers increasingly want both.

## Recommended methodology revision

Based on this survey, the study's evaluation methodology should be revised from:

- 5 custom axes (action accuracy, goal understanding, UI recognition, temporal grounding, hallucination), each 1-5 Likert, scored by Gemini 2.5 Pro LLM-as-judge against psai reasoning steps as reference

...to:

- **VideoGUI-style hierarchical decomposition** (high-level / mid-level / atomic) as the top-level structure
- **ArgusCost-H (hallucination)** + **ArgusCost-O (omission)** as orthogonal scoring within each level
- **DP temporal-ordering penalty** for the mid-level dynamic-action axis
- **GUI-World-style 1-5 similarity-to-golden-answer** as a simpler sanity-check metric alongside ARGUS
- **Dense sentence-level reference captions** for each clip (either written manually or derived from psai reasoning steps)
- All scoring via Gemini 2.5 Pro as primary judge with secondary judge reliability check on 20% subset (per [LLM-as-judge concept](llm-as-judge.md))

**Pilot first**: run on 5 clips to validate that ARGUS-style scoring produces sensible results on our specific content. If it doesn't, fall back to the custom 5-axis rubric but cite ARGUS/GUI-World/VideoGUI as the axes' conceptual grounding.

## Connections

### Sources
- [Computer-use eval benchmarks research notes](../../raw/computer-use-eval-benchmarks-research.md) — full survey with 14 benchmarks and extraction per benchmark

### Concepts
- [LLM-as-judge methodology](llm-as-judge.md) — the judge protocol that runs inside all of these benchmarks

### Studies
- [VLM computer-use comparison study](../studies/vlm-computer-use-comparison.md) — where this landscape informs the methodology
- [Computer-use datasets landscape](computer-use-datasets-landscape.md) — the companion survey of **datasets** (vs this page's survey of **scoring methodologies**)

### Key papers (flagged for potential standalone source pages)
- **GUI-World** — arXiv:2406.10819 (ICLR 2025)
- **ARGUS** — ICCV 2025 (Rawal et al)
- **VideoGUI** — NeurIPS 2024 (Lin et al)
- **WebVoyager** — arXiv:2401.13919 (ACL 2024)
- **Mind2Web** — NeurIPS 2023

## Open questions

1. **Is psai's reasoning-step annotation dense enough to serve as ARGUS reference captions?** Need to inspect the raw psai data before committing to ARGUS methodology.
2. **Has VideoGUI's eval code been released?** Check repo at study execution time. If still TODO, reimplement or fall back.
3. **Can we run GUI-World's judge prompt against psai with our own golden answers?** Feasibility depends on writing ~20 golden answers manually. Probably yes.
4. **Does ARGUS work when the "reference" is synthetic** (LLM-generated from psai reasoning steps) rather than human-written? Unvalidated — would need a pilot to confirm.
5. **What's the right granularity for reference captions**? ARGUS uses ~19 sentences per video. psai reasoning steps are 0-25 per task. Close enough but not identical distributions.
