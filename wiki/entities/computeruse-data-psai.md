---
title: "computeruse-data-psai"
type: entity
tags: [dataset, computer-use, psai, mp4, mit-license, primary-study-dataset]
created: 2026-04-10
updated: 2026-04-10
sources: [computer-use-datasets-research]
---

# computeruse-data-psai

**The primary dataset for the VLM computer-use comparison study.** Alone among the six candidates surveyed, it ships actual MP4 video files with task-level ground truth and is MIT-licensed. Fetchable per-file, so we don't have to pull 49 GB to get started.

**HF**: [`anaisleila/computer-use-data-psai`](https://huggingface.co/datasets/anaisleila/computer-use-data-psai)
**License**: MIT (commercial OK, results publishable)
**Ingested**: 2026-04-10 via research subagent

## Shape

| Field | Value |
|---|---|
| **Total tasks** | 3,167 unique (+100 duplicates) |
| **Total size** | 49.2 GB (videos 16.9 GB, DOM 24.4 GB, parquet 7.87 GB) |
| **Video format** | MP4, ~1920×1080 |
| **FPS** | Not published on card (millisecond event timestamps in traces suggest native recording FPS varies by session) |
| **Clip duration** | **Not published** — variable, often 30s to several minutes |
| **Content split** | 70% browser, 30% desktop |
| **Coverage** | 294 sites, 173 apps |
| **Difficulty labels** | Easy 79%, Medium 17%, Hard 4% |
| **Access** | `load_dataset(...)` OR `hf_hub_download` per-file |

## Annotations (what the ground truth gives you)

- **Click / keyboard events** with millisecond-accurate (x, y, t) timestamps
- **DOM HTML snapshots** at key moments — 55.8% coverage (browser tasks only)
- **Screenshots** at key moments — 42.6% coverage
- **Reasoning steps** — 0-25 per task, natural-language step descriptions
- **Task descriptions** — what the user was instructed to do
- **Difficulty labels** (Easy / Medium / Hard)

This is **richer ground truth than any other candidate** that also ships video. It supports both automated scoring (compare VLM's extracted actions against click event timestamps) and LLM-as-judge scoring (compare VLM's task description against reference reasoning steps).

## Representative task

> *"Use the top-right search bar to look up 'privacy policy,' open the Privacy Policy page, extract key information about data collection practices."*

This is the right shape for the study: a multi-step goal with clear sub-actions (search → open page → read), verifiable against click events (did the VLM correctly identify the search bar interaction?) and against the reasoning steps (did the VLM understand the overall goal?).

## Known limitations

- **100 duplicates** in the 3,167 tasks — must dedupe before sampling
- **DOM missing for desktop tasks** (30% of the corpus has no DOM ground truth)
- **Possible PII** on some sites — filter or redact before publishing specific clip samples
- **Site drift** — sites may have changed since the 2025 capture; the recorded clicks are still valid as visual events but the target pages may no longer exist
- **Clip durations unknown** — we have to probe before committing to a sample

## Clip selection strategy for first study pass

1. Pull the dataset index (parquet metadata without downloading videos)
2. **Dedupe** the 100 duplicates
3. **Filter** to Difficulty ∈ {Easy, Medium} — skip the 4% Hard tail for first-pass consistency
4. **Filter** to tasks with DOM snapshots (strongest ground truth for scoring)
5. **Sample 10 browser tasks + 10 desktop tasks** — balance against the natural 70/30 skew
6. Run `ffprobe` on the 20 selected MP4s, confirm **median duration < 60s** and **max < 120s**
7. If any exceed 120s, either replace or segment into ≤60s windows
8. **Freeze the manifest** as a JSON file in `raw/datasets/psai-first-pass/manifest.json` for reproducibility

### Why this sample shape

- **N=20**: large enough to see patterns, small enough to run by hand, fits Gemma 4's 60s cap with room to spare
- **Difficulty filter**: Easy+Medium covers 96% of the corpus; Hard may include edge cases that confuse first-pass analysis
- **DOM coverage filter**: stronger ground truth for scoring, and filters out desktop-only tasks which are a different distribution
- **Browser/desktop balance**: 70/30 is the natural distribution; manually balance for the small sample so desktop isn't just 6 clips
- **60s cap**: Gemma 4's hard ceiling ([details on Gemma 4 entity](gemma-4.md)). Molmo 2 and Gemini both handle much longer but we match Gemma's limit for apples-to-apples

## Access pattern

### Sample 20 clips without cloning 49 GB

```python
from huggingface_hub import hf_hub_download
from datasets import load_dataset

# Step 1: pull metadata only (parquet, small)
ds_meta = load_dataset(
    "anaisleila/computer-use-data-psai",
    split="train",
    streaming=True,  # don't materialize all 49 GB
)

# Step 2: filter + sample
selected = []
for row in ds_meta:
    if row["difficulty"] in ("Easy", "Medium") \
       and row.get("dom_available") \
       and not row["is_duplicate"]:
        selected.append(row)
    if len(selected) >= 20:
        break

# Step 3: pull only the selected video files
for row in selected:
    hf_hub_download(
        repo_id="anaisleila/computer-use-data-psai",
        filename=row["video_path"],
        repo_type="dataset",
        local_dir="raw/datasets/psai-first-pass/",
    )
```

**Actual parquet field names are an open question** (flagged below) — need to inspect the schema before this code works verbatim. The pattern is correct regardless: **metadata streaming + selective file download** rather than full 49 GB clone.

## Connections

- [Computer-use datasets landscape](../concepts/computer-use-datasets-landscape.md) — survey of all six candidates and why this one won
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — the study that uses this dataset
- [Video tokenization](../concepts/video-tokenization.md) — why the 60s cap matters for Gemma 4 but not Molmo 2 / Gemini
- [Gemma 4 entity](gemma-4.md) — the model that sets the 60s / 32-frame upper bound

## Open questions

1. **Exact parquet schema**: what field names are used for difficulty, dom_available, is_duplicate, video_path? Need to pull metadata and inspect before the access-pattern code above works.
2. **Actual clip duration distribution**: median? max? tail behavior? Requires ffprobe on ~50 random samples to know the real shape.
3. **PII filter**: does the dataset include any pre-computed PII flags, or do we need our own? For published samples, conservative filtering is required.
4. **Reasoning step format**: are reasoning steps free-form text, or schema-constrained (e.g. one per (action, intent) pair)? Shapes the LLM-as-judge prompt.
5. **Are the recorded click coordinates in screen space** or normalized (0-1000 like Molmo 2)? Affects how we compare Molmo 2's pointing output against ground truth.

## Runner-up / scale-up path

**[AgentNet (OpenCUA)](https://huggingface.co/datasets/xlangai/AgentNet)** is the natural scale-up once the first pass validates methodology:

- 22.6K trajectories, ~200 GB (xlang-ai)
- MIT-licensed
- **Richer annotations**: reflective CoT reasoning per step, accessibility trees, pyautogui code per action
- **But**: PNG step sequences, not MP4 — must re-encode to MP4 at 1 FPS before VLMs can consume
- **HF dataset viewer is currently broken** (schema mismatch, `DatasetGenerationCastError`) but direct download works

Worth adopting as the "expanded study" dataset after the first pass proves we can score outputs reliably. The pyautogui ground truth gives us **programmatic action verification** — we can actually check whether a VLM correctly extracted the action that was performed, not just that it described it plausibly.

## Disqualified candidates (survey context)

From the [landscape review](../concepts/computer-use-datasets-landscape.md):

- **OSWorld** — no pre-recorded video, requires running live VMs
- **ScreenAgent** — JPG sequences, not MP4; needs stitching
- **UI-Vision** — static images only, not video; great for a companion still-image study
- **Screen Content Video** — video-compression quality dataset, wrong task (no computer-use ground truth)
