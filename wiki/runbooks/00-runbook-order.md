---
title: "Runbook execution order"
type: runbook
tags: [runbook, execution-order, overview]
created: 2026-04-10
updated: 2026-04-10
execution_log: [2026-04-10 runpod-only-path]
---

> **First pass executed 2026-04-10 evening via the RunPod-only path.** Runbooks 01 (direnv setup on laptop), 02 (pod bootstrap), 03 (dataset sampling), 04 (vLLM serving), 06 (main harness), 07 (judge — primary only) all ran. **Runbook 05 (smoke test) was descoped** in favor of a 3-call manual spot check. Runbook 02a (laptop-dev alternative) was not used. Actual total cost: ~$13 — matched the lowest laptop-first estimate below.

# Runbook execution order

**How the runbooks compose** into a full execution of the [VLM computer-use comparison study](../studies/vlm-computer-use-comparison.md).

## Order

```
01-direnv-gcp-setup.md           ← on laptop, before anything else
       │
       ▼
 ┌───────────────┴───────────────┐
 ▼                               ▼
02-runpod-pod-bootstrap.md    02a-laptop-dev-alternative.md
 (RunPod H100, consistent)     (RTX 4090, zero pod cost)
       │                               │
       └───────────────┬───────────────┘
                       ▼
             (execution host ready)
                       │
                       ▼
03-dataset-sampling.md            ← ~15 min; psai already cached on laptop
       │       (produces raw/datasets/psai-first-pass/manifest.json)
       ▼
04-vllm-serving.md                ← serve up to 3 open models
       │       (laptop: 2 sequential. pod: all 3 sequential. 31B is pod-only.)
       ▼
05-smoke-test.md                  ← 2×2×3 matrix, ~30-45 min
       │       (60 inference + 60 judge calls, go/no-go decision)
       ▼
06-harness-execution.md           ← full study run, ~1-2 hrs
       │       (100 inference calls. Laptop: 2 models + 2 Gemini API. Pod: 31B.)
       ▼
07-judge-scoring.md               ← primary + secondary judge, ~30-45 min
       │       (laptop — just Vertex AI API calls)
       ▼
   results → wiki/studies/vlm-computer-use-comparison.md
```

**Total wall time**: 3-4 hours from fresh pod to results in hand.

**Total cost**, three strategies:

| Strategy | Pod time | API cost | Total |
|---|---|---|---|
| **Laptop-first** (Molmo 2 + Gemma 4-26B local, RunPod only for Gemma 4-31B) | ~1 hr × $3/hr = $3 | ~$8 | **~$11** |
| **Laptop-only smoke test** (smoke on laptop, full run on pod) | ~2-3 hr × $3/hr = $6-9 | ~$8 | **~$14-17** |
| **RunPod-only** (everything on pod, most reproducible) | ~3 hr × $3/hr = $9 | ~$8 | **~$17** |

**Laptop-first** is the cheapest and fastest to iterate on. **RunPod-only** is the most reproducible. Call it based on budget.

## Hard prerequisites before starting

- Laptop has `direnv`, `gcloud`, `uv`, and a funded GCP project
- HF token with access to `allenai/Molmo2-8B`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it`
- RunPod account with H100 quota (needed for Gemma 4-31B minimum; everything else if going all-RunPod)
- `direnv` installed locally; `.envrc` populated (see `01-direnv-gcp-setup.md`)
- **For laptop-first path**: NVIDIA GPU with ≥ 16 GB VRAM (RTX 4090 24 GB tested), CUDA 12+ driver, Linux (tested on Bazzite 43)
- **Cached HF models** (optional but saves download time): `~/.cache/huggingface/hub/` populated with Molmo 2-8B, Gemma 4-26B A4B, psai dataset. Alberto's laptop has all of these already.

## What each runbook produces

| Runbook | Output | Purpose |
|---|---|---|
| 01 direnv-gcp-setup | `.envrc` on laptop with GCP ADC + VERTEXAI env vars | Laptop-side credentials |
| 02 runpod-pod-bootstrap | Running RunPod H100 pod with HF cache + dependencies | Execution environment |
| 03 dataset-sampling | `manifest.json` with 20 psai clips (10 browser + 10 desktop) | Ground truth for the study |
| 04 vllm-serving | 3 vLLM processes serving Molmo 2-8B, Gemma 4-26B A4B, Gemma 4-31B on separate ports | Open model inference endpoints |
| 05 smoke-test | `smoke-results.parquet` — 60 rows, 2×2×3 matrix, go/no-go decision | Validate structured output before main run |
| 06 harness-execution | `raw-responses.parquet` — 100 rows of model outputs | The actual VLM comparison data |
| 07 judge-scoring | `judge-scores.parquet` + `comparison.csv` | Final scored results |

## Decision gates

The runbook sequence has two decision gates where you either proceed or abort:

### Gate 1: Smoke test (after runbook 05)

- **Schema compliance** ≥ 95% on all three open models → proceed
- **Format-tax delta** ≤ 5pp on reasoning axes with reasoning-first ordering → proceed
- **Either threshold missed** → fall back to free-form baseline, revise study methodology, retry smoke test

See the [structured output quality concept](../concepts/structured-output-quality.md) for the expected deltas from published literature.

### Gate 2: Judge reliability (after runbook 07)

- **Spearman ρ** between primary (Gemini 2.5 Pro) and secondary judge (GPT-4o or Claude) on 20% subset ≥ 0.6 per axis → trust the comparison
- **Self-preference bias check**: Gemini 2.5 Pro's mean score for Gemini target models vs secondary judge's mean score → any >0.3 gap is suspicious, document and caveat
- **Reliability below threshold** → treat results as descriptive not comparative, add explicit reliability caveat to study page

See the [LLM-as-judge concept](../concepts/llm-as-judge.md) for the reliability methodology.

## Rollback and re-run

Every runbook is idempotent. Re-running produces the same outputs unless inputs change (different clip sample, different model config, different prompt template). The `raw/` directory accumulates all intermediate artifacts — nothing gets overwritten silently.

If a runbook fails mid-step, the discoveries log at the bottom of that runbook captures what went wrong. Review the log before re-running to avoid hitting the same failure twice.

## Where the results land

- **`raw/datasets/psai-first-pass/manifest.json`** — frozen clip manifest
- **`raw/model-outputs/first-pass/raw-responses.parquet`** — VLM outputs, 100 rows
- **`raw/model-outputs/first-pass/judge-scores.parquet`** — judge scores, 100-300 rows depending on reliability check coverage
- **`raw/model-outputs/first-pass/comparison.csv`** — pivot table, clips × models × axes, final comparison
- **Study page `wiki/studies/vlm-computer-use-comparison.md`** — Results and Findings sections filled in

## Connections

- [VLM computer-use comparison study](../studies/vlm-computer-use-comparison.md) — the study methodology these runbooks execute
- [Structured output quality concept](../concepts/structured-output-quality.md) — the empirical finding that drives the smoke test design
- [LLM-as-judge methodology](../concepts/llm-as-judge.md) — the judge protocol runbook 07 implements
- [computeruse-data-psai entity](../entities/computeruse-data-psai.md) — the dataset runbook 03 samples from
