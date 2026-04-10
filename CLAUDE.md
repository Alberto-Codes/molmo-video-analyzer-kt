# molmo-video-analyzer-kt Wiki Schema

A personal knowledge base centered on **empirical VLM comparison for computer-use video understanding**. Study-first, not primitives-first. Primitives get ingested as they become relevant to the study.

Maintained by Alberto-Codes. Sibling project to `../vllm-kt` (which focuses on TurboQuant + KV cache compression).

## Current study

**Goal**: Empirically compare Molmo 2, Gemma 4, and Gemini (recent) on computer-use video understanding using open-source datasets. Produce defensible per-model statements about quality, limitations, failure modes, and cost/latency tradeoffs.

**Status**: Bootstrapping — primitives being ingested before any run starts.

## Directory layout

```
raw/                     # Immutable source documents (cards, papers, dataset samples, model outputs)
  assets/                # Downloaded images and figures
  model-outputs/         # Raw transcripts from model runs, archived per-study
wiki/                    # LLM-maintained markdown pages (never edit raw/)
  overview.md            # Study goal, status, headline findings
  index.md               # Catalog of all wiki pages (read first when querying)
  log.md                 # Chronological record of ingests, runs, findings
  studies/               # Comparative studies — the primary deliverables
  sources/               # One page per ingested source (model card, paper, docs, dataset)
  entities/              # One page per model, dataset, project, tool, or organization
  concepts/              # One page per technique, algorithm, or idea (video processing, prompting, eval metrics)
  runbooks/              # How-to-run-the-study recipes (pod setup, install sequence, run commands)
```

The **`studies/`** directory is the differentiator from `vllm-kt`. Studies are the primary deliverables here; primitives support them.

## Page Conventions

### Frontmatter

Every wiki page starts with YAML frontmatter:

```yaml
---
title: Page Title
type: study | source | entity | concept | runbook
tags: [molmo2, gemma-4, gemini, computer-use, vlm, video]
created: 2026-04-10
updated: 2026-04-10
sources: [molmo2-card, gemma4-card]  # source page slugs this draws from
---
```

### Cross-references

Standard markdown links with relative paths: `[Molmo 2](../entities/molmo-2.md)`. Render in Obsidian and GitHub.

### Study pages (`wiki/studies/`)

Each comparative study gets a page with:
- **Research question**: the one-sentence goal
- **Methodology**: datasets, models, prompts, metrics, evaluation protocol
- **Results**: tables, per-model findings, failure modes
- **Limitations**: what's NOT claimed, sample size caveats, known biases
- **Next steps**: what would strengthen the claim, what's the follow-up

Studies are living documents — updated as more data comes in.

### Source pages (`wiki/sources/`)

Per the vllm-kt convention. Summary + key data + connections + open questions.

### Entity pages (`wiki/entities/`)

Models (Molmo 2, Gemma 4, Gemini), datasets (OSWorld, UI-Vision, etc.), orgs (Ai2, Google DeepMind), tools (vLLM, HF transformers, Vertex AI).

### Concept pages (`wiki/concepts/`)

Video understanding specific: image-vs-video tokenization, frame sampling strategies, temporal grounding, LLM-as-judge, prompting for vision models.

### Runbook pages (`wiki/runbooks/`)

Reproducible execution recipes. Each runbook has: purpose, hardware, env setup, install sequence, run commands, expected outputs, gotchas. Modeled after `../vllm-kt/wiki/runbooks/tq-throughput-benchmark.md`.

## Environment & secrets pattern

This project uses **direnv** for per-directory env vars and secrets. `.envrc` is git-ignored; `.envrc.example` is checked in and documents the expected variables.

Key env vars expected:

```bash
# HuggingFace access (gated models like Gemma 4)
export HF_TOKEN=hf_...

# Gemini access (one of these)
export GEMINI_API_KEY=...                       # AI Studio (simpler)
export GOOGLE_APPLICATION_CREDENTIALS=~/.config/gcloud/application_default_credentials.json  # Vertex AI

# Optional: GCP project for Vertex AI
export GOOGLE_CLOUD_PROJECT=...
export GOOGLE_CLOUD_LOCATION=us-central1

# For runs on RunPod H100 — inherits from vllm-kt pattern
# HF_HOME=/workspace/hf (set by pod template, bridged via /proc/1/environ)
```

Run `direnv allow` after cloning or updating `.envrc`. See `wiki/runbooks/direnv-gcp-setup.md` (pending) for full setup.

## Workflows

### Ingest a new source

1. Place source doc in `raw/` (e.g., `raw/molmo2-hf-card.md`).
2. Read the source completely.
3. Create a summary page in `wiki/sources/` or `wiki/entities/` as appropriate.
4. Update or create related entity and concept pages.
5. Update `wiki/index.md` with any new pages.
6. Append entry to `wiki/log.md`.

### Run a study

1. Draft the study page in `wiki/studies/` with the research question, methodology, and evaluation protocol **before any run**.
2. Create a runbook page with the exact pod/env/install/run sequence.
3. Execute the run; capture raw outputs to `raw/model-outputs/<study-slug>/`.
4. Fill the results section of the study page with observations.
5. Update `wiki/log.md` and cross-link from affected entities.

### Answer a query

1. Read `wiki/index.md`, then the specific study/entity/concept pages.
2. If wiki is insufficient, search `raw/` for detail.
3. Synthesize with citations to wiki pages.

## Domain focus

This wiki tracks the intersection of:

- **Vision-language models** that can handle video natively (Molmo 2, Gemma 4 vision variants, Gemini)
- **Computer-use video** as the target domain — screen recordings, task demonstrations, workflow captures
- **Open-source datasets** with ground truth (OSWorld, UI-Vision, OpenCUA, ScreenAgent, computeruse-data-psai, Screen Content Video)
- **Evaluation methodology** for open-ended VLM outputs (LLM-as-judge, structured extraction metrics, temporal grounding)
- **Serving infra** pragmatically (vLLM for local open models, Vertex AI or AI Studio for Gemini, HF transformers as fallback)

Out of scope (for now):
- TurboQuant / KV cache compression (covered in `../vllm-kt`)
- Training or fine-tuning — we're evaluating off-the-shelf checkpoints
- Audio understanding (Molmo and Gemma 4 are vision-only; audio needs Whisper or similar)

## Conventions

- Keep pages concise. Prefer tables and bullet points over prose.
- Always cite source pages when stating facts.
- Use `updated:` frontmatter to track when a page was last revised.
- When new information contradicts existing pages, update the page and note the contradiction in the log.
- **Fresh ingest**: even if `../vllm-kt` has a page on Molmo 2 or Gemma 4, this wiki creates its own. These are parallel knowledge bases with different framings; don't cross-reference into sibling kts.
