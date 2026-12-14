# molmo-video-analyzer-kt

A research notebook comparing vision-language models on **computer-use video
understanding**: given a screen recording, how well does a model describe what
the user is doing?

It compares two open models with native video input, **Molmo 2** and
**Gemma 4**, against **Gemini 2.5 Flash and Pro** on an open dataset, scored
by an LLM judge on a five-axis rubric.

This is a knowledge base and an experiment record, not an installable package.
"kt" is short for knowledge tree: the `wiki/` pages are written and
cross-linked as the study runs.

## Headline result

First pass, April 2026: 20 tasks from the `psai` dataset, cut into 48
sixty-second chunks, 240 inference calls across 5 models, 239 of 240 judged.

| Model | Task-level score (out of 5) |
|---|---|
| Gemini 2.5 Pro | 4.52 |
| Gemini 2.5 Flash | 4.15 |
| Gemma 4 31B | 3.82 |
| Gemma 4 26B A4B | 3.67 |
| Molmo 2 8B | 2.02 |

Three tiers: closed frontier, open frontier, and Molmo 2 well behind on UI
content.

**Read this before quoting the table.** The judge was Gemini 2.5 Pro, so the
two Gemini rows may be inflated by self-preference. A secondary judge has not
been run, and until it is the Gemini rankings are provisional. The Gemma and
Molmo rankings do not depend on it. With 20 tasks, the gap between the two
Gemma variants is within noise.

## What else is here

- **A negative result.** A second pass tested whether hand-written, per-model
  prompts would raise each model's score. All four pre-registered hypotheses
  failed, and four of the five models scored lower. See
  [the capability ceiling study](wiki/studies/vlm-computer-use-capability-ceiling.md).
- **Evolved prompts.** A third pass used evolutionary prompt optimisation
  ([gepa-adk](https://github.com/Alberto-Codes/gepa-adk)) against the same
  judge. Summarised in
  [Study 2](wiki/studies/memo-study2-ceiling-and-optimization.md).
- **Operational findings** from running the models: serving flags, version
  pitfalls, and API behaviours that are not in the vendors' documentation.
  These are recorded in the runbooks and entity pages.

## Where to start

| If you want | Read |
|---|---|
| The summary memo | [wiki/studies/computer-use-vlm-evaluation-memo.md](wiki/studies/computer-use-vlm-evaluation-memo.md) |
| Study 1, the like-for-like comparison | [wiki/studies/memo-study1-apples-to-apples.md](wiki/studies/memo-study1-apples-to-apples.md) |
| Per-model write-ups | [Molmo 2](wiki/studies/memo-molmo2.md), [Gemma 4](wiki/studies/memo-gemma4.md) |
| Goals, status and open questions | [wiki/overview.md](wiki/overview.md) |
| Every page, catalogued | [wiki/index.md](wiki/index.md) |
| What happened, in order | [wiki/log.md](wiki/log.md) |

## Layout

```
wiki/       the written record: studies, concepts, entities, sources, runbooks
scripts/    the harness, judge, scorers and prompt-evolution runs
raw/        source material and run artefacts: model outputs, judge scores, pod logs
```

`raw/datasets/` is git-ignored apart from the task manifest; the videos come
from the public `psai` dataset and are not redistributed here.

## Reproducing

The scripts are the ones that produced the results, kept as a record. They are
not packaged, and there is no dependency file: the runbooks in
[wiki/runbooks/](wiki/runbooks/) give the install sequence and commands used
on a rented GPU pod. Expect to adapt them. Credentials are read from the
environment; `.envrc.example` lists the variables.

## Status

The first two passes are complete and written up. Not done: the secondary
judge, the TurboQuant video quality study (a stub with pre-registered
hypotheses), and the directions listed in
[future-directions.md](wiki/studies/future-directions.md). The repository has
not been updated since April 2026.

## Licence

The scripts and the original writing in `wiki/` are released under the
[MIT licence](LICENSE). Files under `raw/` that reproduce or summarise
third-party material (model cards, vendor documentation, papers, dataset
manifests) remain under their original terms.
