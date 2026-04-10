---
title: "TurboQuant video quality impact study"
type: study
status: stub
tags: [study, turboquant, vllm, kv-compression, video-quality, follow-up]
created: 2026-04-10
updated: 2026-04-10
sources: [vllm-pr-38479-external]
---

# TurboQuant video quality impact study

**Research question**: Does TurboQuant KV cache compression (vLLM PR #38479 + fork PR #7) degrade VLM quality on **video understanding tasks** specifically, and if so, by how much per model, per evaluation axis, and at what compression ratio?

**Status**: **Stub**. Pre-registered methodology. Will run as a follow-up to the [VLM computer-use comparison](vlm-computer-use-comparison.md) primary study, **reusing the primary's pod, clips, prompts, and judge** to minimize confounds and cost.

## Why this study matters

The sibling `../vllm-kt` project has validated TurboQuant on:
- **Text NIAH** (passkey retrieval) — 100% at 16K on Qwen2.5-3B, Qwen3-4B, Devstral-Small
- **GSM8K** — reasoning over short contexts, 8-model multi-validation
- **Long text** — compression ratios of 3.43-3.88× across full-attention models

**None of this is video.** TurboQuant's rotation + Lloyd-Max centroid assumptions were validated against natural text distributions. KV cache for a video VLM holds a fundamentally different distribution: sparse high-magnitude vision tokens from the vision encoder, interleaved with dense low-magnitude language tokens.

**Open question the TQ community has been circling**: does the compression-quality tradeoff that holds on text hold on video?

- Natural candidate test cases don't exist in the literature
- No published benchmarks on TQ-compressed video quality
- Alberto-Codes uniquely has: (a) the TQ infra knowledge, (b) the fork branch access, (c) the benchmark runbook, AND (d) the VLM comparison methodology from the primary study

This study generates the **first empirical datapoint on TQ + video** in the entire TQ ecosystem. It's a defensible contribution back to both vllm-kt and the upstream PR #38479 review process.

## Research question (refined)

Given the primary study's scores for each (clip, model) pair on free-form computer-use video description, what happens when we re-run the same open-weight models through a TQ-enabled vLLM backend?

**Sub-questions**:

1. **Per-model delta**: Does each open model (Molmo 2-8B, Gemma 4-26B MoE, Gemma 4-31B dense) degrade, improve, or stay flat under TQ?
2. **Per-axis delta**: Does TQ hit some evaluation axes harder than others? Expected: fine-grained axes (action accuracy, UI element recognition) degrade more than coarse axes (goal understanding).
3. **Per-architecture delta**: Do MoE models handle TQ differently than dense? Do larger vision encoders absorb quant noise better?
4. **Per-clip delta**: Are there specific clips where TQ degrades *catastrophically* (the sliding-window-collapse pattern from Gemma 3 in vllm-kt's 2026-04-06 research)?

## Hypotheses (pre-registered)

| # | Hypothesis | Rationale |
|---|---|---|
| **H1** | Mean delta across all (clip × model × axis) cells is within ±0.5 on the 1-5 scale | TQ validated as near-lossless on text NIAH; if video distributions are similar enough, small degradation |
| **H2** | Larger vision encoders (Gemma 4 550M for 26B/31B) degrade less than smaller ones (Molmo 2's 380M SigLIP 2) | Larger capacity absorbs quant noise better — the standard capacity-vs-precision argument |
| **H3** | Action-accuracy and UI-element-recognition axes degrade more than goal-understanding and temporal-grounding | Fine-grained visual detail is more sensitive to KV cache precision loss; high-level summaries are robust |
| **H4** | At least one model will show no statistically significant degradation (TQ is free for that model) | MoE or larger models plausibly have enough spare capacity |
| **H5** | At least one clip will show catastrophic degradation (≥2.0 drop) on at least one model | Follows the vllm-kt sliding-window-collapse pattern; worth flagging for analysis |

Pre-registering hypotheses keeps us honest about what we expected vs what the data shows, and prevents post-hoc narrative construction.

## Methodology

### What we reuse from the primary study

- **Clips**: same 20-clip manifest from `raw/datasets/psai-first-pass/manifest.json`
- **Prompt**: identical template
- **Frame sampling**: 1 FPS × 32 frames max, identical pre-decoding via torchcodec
- **Judge**: Gemini 2.5 Pro with the same 5-axis rubric
- **Pod**: same H100 RunPod session (no separate pod spin-up)

### What's different

**Models tested** (only open-weight, TQ-applicable):

| Model | Primary study config | TQ study config |
|---|---|---|
| Molmo 2-8B | Stock vLLM nightly, `hosted_vllm/allenai/Molmo2-8B` | Fork PR #7 branch, same endpoint but `--kv-cache-dtype tq-t4nc` |
| Gemma 4-26B A4B MoE | Stock vLLM, `hosted_vllm/google/gemma-4-26B-A4B-it` | Fork PR #7 branch, `--kv-cache-dtype tq-t4nc` |
| Gemma 4-31B dense | Stock vLLM, `hosted_vllm/google/gemma-4-31B-it` | Fork PR #7 branch, `--kv-cache-dtype tq-t4nc` |

**Gemini is NOT tested** — we can't apply TQ to a closed API. Gemini results from the primary study serve as an absolute-quality reference point, not a TQ comparison.

### TQ config

- **Preset**: `tq-t4nc` (4-bit K + 4-bit V, norm correction enabled) — the canonical validated config from vllm-kt
- **Boundary layers**: `TQ_BOUNDARY_LAYERS=0` (default; the boundary FP8 passthrough mechanism is a separate validation axis)
- **Branch**: fork PR #7 (`vibhavagarwal5/vllm@perf/tq-fused-store-and-decode-cleanup`), via the manual rsync overlay pattern from the sibling vllm-kt runbook
- **flash_attn.py patch**: the 1-line `<=0` patch from vllm-kt's 2026-04-10 session (documented in sibling runbook)

### Install sequence (leveraging vllm-kt work)

1. Primary study runs first on stock nightly — produces baseline scores, exhausts the stock-vllm configurations
2. Teardown stock vLLM serve processes
3. Manual rsync overlay: `git clone --depth 1 --branch perf/tq-fused-store-and-decode-cleanup https://github.com/vibhavagarwal5/vllm.git /tmp/v && rsync -a --include='*/' --include='*.py' --include='*.pyi' --exclude='*' /tmp/v/vllm/ $(python -c "import vllm,os; print(os.path.dirname(vllm.__file__))")/`
4. Apply the `flash_attn.py` assertion patch
5. Start TQ-enabled vLLM serve for each of the three open models
6. Re-run the primary study's inference loop against the TQ endpoints
7. Re-run the judge on the TQ outputs

**No new runbook needed** — this is a direct application of `../vllm-kt/wiki/runbooks/tq-throughput-benchmark.md`'s install pattern.

### Harness (reuses primary study's code)

```python
# Same harness, toggle an `is_tq` flag
MODELS = [
    # ... primary stock models ...
    {
        "name": "molmo2-8b-tq",
        "family": "molmo2_vllm",
        "model": "hosted_vllm/allenai/Molmo2-8B",
        "api_base": "http://localhost:8003/v1",  # TQ serve on different port
        "api_key": "EMPTY",
        "tq_enabled": True,
    },
    # ... gemma4-26b-tq, gemma4-31b-tq ...
]

# Run inference + judge → same output schema, adds tq_enabled column
```

Judge results land in a separate parquet: `raw/model-outputs/tq-follow-up/judge-scores.parquet`.

### Analysis

**Primary output**: delta table

| Model | Axis | Stock mean | TQ mean | Delta | 95% CI | Significant? |
|---|---|---|---|---|---|---|
| Molmo 2-8B | Action accuracy | ? | ? | ? | ? | ? |
| Molmo 2-8B | Goal understanding | ? | ? | ? | ? | ? |
| ... 5 axes × 3 models = 15 rows ... |

Mean aggregated across 20 clips. 95% CI via bootstrap resampling (paired per clip). Significance at α=0.05 with Bonferroni correction for 15 comparisons.

**Secondary output**: per-clip failure plot

Scatter plot of stock score vs TQ score per clip. Points near the diagonal are clips where TQ doesn't matter; points far below the diagonal are clips where TQ causes catastrophic degradation. Any outliers get a qualitative writeup.

**Tertiary output**: per-model KV cache memory savings table (measured from vLLM server logs, same format as vllm-kt's H100 benchmark) — we care about the quality-vs-capacity tradeoff, not just quality.

## Cost and timeline estimate

| Line item | Estimate |
|---|---|
| Gemini 2.5 Pro judge (60 additional calls: 20 clips × 3 models) | ~$0.30 |
| RunPod H100 **additional** time (assume primary is done and we're extending the session) | ~$3-5 |
| **Total additional cost** | **~$4-6** |

**Additional wall time**: 45-60 minutes if we stay in the same pod session. Install overlay + server restart cycles are the dominant cost.

**Net**: negligible incremental spend, high information value.

## Deliverables

1. **`raw/model-outputs/tq-follow-up/raw-responses.parquet`** — 60 rows of TQ model outputs
2. **`raw/model-outputs/tq-follow-up/judge-scores.parquet`** — 60 rows of 5-axis judge scores under TQ
3. **`raw/model-outputs/tq-follow-up/delta-table.csv`** — stock vs TQ delta with confidence intervals
4. **This study page** — updated Results and Findings
5. **Per-model quality-vs-capacity tradeoff note** cross-linked back to `../vllm-kt/wiki/sources/vllm-pr-38479.md`
6. **If findings are interesting**: a comment on upstream vllm-project/vllm#38479 summarizing the video quality delta — would be a novel contribution the PR thread hasn't seen

## Results

_Pending — depends on primary study running first._

## Findings

_Pending._

## Next steps (after this study)

Depending on what we find:

- **If H1 holds (small degradation across the board)**: TQ is safe for video. Document the clean result and recommend TQ for memory-constrained production VLM video serving.
- **If H2 holds (larger encoders absorb more)**: quantify the capacity-vs-precision frontier. Could inform future TQ-on-vision research — larger models are safer TQ targets.
- **If H3 holds (fine-grained axes hit harder)**: recommend TQ for "high-level summarization" use cases but not for "UI element extraction" or "precise action tracking" use cases. Domain-specific recommendation.
- **If H5 holds (at least one catastrophic clip)**: investigate the clip. Is it long context? Is it text-dense? Is it specific to a vision encoder architecture? Could unblock a TQ+video-specific quality fix.
- **Expand to other TQ configs**: test `tq-k8v4` (boundary FP8 passthrough) and `tq-k3v4nc` (3-bit asymmetric) to map the quality-vs-compression frontier on video

## Connections

- [VLM computer-use comparison study](vlm-computer-use-comparison.md) — the primary study this depends on
- [Gemma 4 entity](../entities/gemma-4.md) — one of the tested models; vllm-kt has historical TQ validation on 26B MoE
- [Molmo 2 entity](../entities/molmo-2.md) — tested model; vllm-kt has TQ validation on the HF-DynamicCache path, not the native vLLM backend
- [computeruse-data-psai entity](../entities/computeruse-data-psai.md) — the clip source
- [LiteLLM entity](../entities/litellm.md) — transport layer, unchanged between stock and TQ runs
- **Sibling wiki**: `../vllm-kt/wiki/sources/vllm-pr-38479.md` — the TurboQuant attention backend PR being exercised
- **Sibling wiki**: `../vllm-kt/wiki/runbooks/tq-throughput-benchmark.md` — install pattern + discoveries log we'll reuse

## Pre-registration note

This methodology page is written **before the primary study has run**. Hypotheses H1-H5 are pre-registered and should not be retroactively edited after seeing the data. Post-run edits go in a clearly marked "Post-hoc analysis" section, not in the Hypotheses section.

This matters because TQ video quality is a question nobody has answered, which means the answer — whichever way it goes — is going to feel significant. Pre-registering prevents the "I guessed right all along" narrative inflation that kills credibility of informal studies.
