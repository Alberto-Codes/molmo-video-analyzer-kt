---
title: "Computer-use datasets landscape"
type: concept
tags: [datasets, computer-use, screen-recording, dataset-survey]
created: 2026-04-10
updated: 2026-04-10
sources: [computer-use-datasets-research]
---

# Computer-use datasets landscape

Survey of six open-source datasets for computer-use video understanding. Most turn out to be unsuitable as **primary** study data for different reasons. One clear winner.

## Ranking summary

| # | Dataset | Verdict | Reason |
|---|---|---|---|
| 1 | **computeruse-data-psai** | ✅ **Primary** | MP4 videos + task ground truth + MIT license + per-file download |
| 2 | **AgentNet (OpenCUA)** | 🔵 Scale-up | Richer annotations but PNG sequences need re-encoding; HF viewer broken |
| 3 | **UI-Vision** | ⚪ Companion (still-image study) | Static images only — great for isolating vision-tower quality |
| 4 | OSWorld | ❌ Disqualified | No pre-recorded videos — requires running live VMs |
| 5 | ScreenAgent | ❌ Disqualified | JPG sequences, not MP4; needs stitching; bilingual noise |
| 6 | Screen Content Video | ❌ Disqualified | Video-compression quality dataset — wrong task entirely |

## Full comparison

### 1. computeruse-data-psai ✅

[Entity page](../entities/computeruse-data-psai.md). **HF**: `anaisleila/computer-use-data-psai`.

| | |
|---|---|
| Video format | **MP4** ~1920×1080 |
| Annotations | Click/keyboard events (x,y,t), DOM HTML snapshots (55.8%), screenshots (42.6%), reasoning steps (0-25), difficulty labels |
| Size | 3,167 tasks, 49.2 GB total (videos 16.9 GB) |
| License | **MIT** |
| Access | Per-file via `hf_hub_download` — no need to pull 49 GB |
| Content | 70% browser / 30% desktop, 294 sites, 173 apps |

**Why it wins**: the only candidate that ships actual MP4 video files with task-level ground truth. Fetchable per-file so we don't have to touch 49 GB. Click-event + DOM + reasoning-step annotations give both automated scoring hooks and LLM-as-judge context.

**Critical caveat**: clip durations are NOT published. Must `ffprobe` before committing to a sample — if medians exceed 60 seconds, we'll need to segment for Gemma 4's cap.

### 2. AgentNet (OpenCUA) 🔵

**HF**: `xlangai/AgentNet`. **GitHub**: `xlang-ai/OpenCUA`.

| | |
|---|---|
| Format | **PNG screenshots per step, NOT MP4** |
| Size | 22.6K trajectories, ~200 GB, 200+ apps, Windows/macOS/Ubuntu |
| Annotations | Action trajectories, state-action pairs, **reflective CoT reasoning per step**, accessibility trees, alignment/efficiency scores (0-10), difficulty (1-5), **pyautogui code per action** |
| License | **MIT** |
| Access | `huggingface-cli download xlangai/AgentNet`; split zips need merging |

**Why it's runner-up and not primary**: PNG step sequences, not MP4. Must re-encode to MP4 at some chosen FPS before Molmo 2 / Gemma 4 can consume them. Current blocker: **HF dataset viewer is broken** (`DatasetGenerationCastError`, schema mismatch).

**Why it's the natural scale-up**: the CoT reasoning per step + pyautogui code gives **programmatic action verification** — we can check whether a VLM correctly extracted the action that was performed, not just that it described it plausibly. After the first pass on psai validates the study methodology, this is the dataset to expand to.

### 3. UI-Vision ⚪

**HF**: `ServiceNow/ui-vision`. **Paper**: [arXiv:2503.15661](https://arxiv.org/abs/2503.15661).

| | |
|---|---|
| Format | **Static images only** — imagefolder/Parquet. Variable resolution 1,020-3,360 px wide |
| Size | 1,464 rows, 784 MB, 83 apps, 8,200+ query-label pairs, 450+ demonstrations |
| Annotations | Bounding boxes, UI labels, action trajectories, three defined tasks: Element Grounding / Layout Grounding / Action Prediction |
| License | **MIT** |
| Access | `load_dataset("ServiceNow/ui-vision")` — 784 MB, downloads in minutes |

**Why disqualified as primary**: no video. Doesn't exercise Gemma 4's video pipeline or Molmo 2's frame aggregation.

**Why it's the companion option**: **excellent candidate for a still-image version of the comparison**. If we wanted to isolate vision-tower quality from temporal reasoning — "how well does each model identify UI elements in single screenshots" — UI-Vision is the right dataset. Worth a separate follow-up study.

### 4. OSWorld ❌

**GitHub**: `xlang-ai/OSWorld`.

| | |
|---|---|
| Format | **No pre-recorded videos.** VM images + eval scripts |
| Size | 369 tasks across Ubuntu/Windows/macOS |
| Annotations | Initial VM state + executable task-completion scripts |
| License | Apache 2.0 |
| Access | `git clone` + VM provider (VMware/Docker/AWS/Azure) |

**Why disqualified**: this is a **live-execution agent benchmark**, not a video corpus. Videos have to be generated during agent rollouts against real VMs. Heavy infrastructure. Not compatible with "download 5-30 clips in 30 minutes".

**What OSWorld IS good for**: production agent benchmarks where you want ground-truth task completion via executable checks. Orthogonal to our study's scope.

### 5. ScreenAgent ❌

**GitHub**: `niuzaisheng/ScreenAgent`.

| | |
|---|---|
| Format | **JPG screenshot sequences + JSON**, not MP4. Default env 1024×768 |
| Annotations | Bilingual (EN/ZH) task descriptions, prompts, responses, action sequences |
| License | Apache 2.0 |
| Access | GitHub repo; HF mirror returned 401 |
| Content | File ops, web browsing, gaming, desktop |

**Why disqualified**: JPG screenshot sequences must be stitched into video before VLMs consume them. Smaller scale, less polished. Bilingual annotations add noise for English-only eval.

### 6. Screen Content Video ❌

**Homepage**: https://videoprocessing.github.io/screen-content-dataset

| | |
|---|---|
| Format | **.mkv lossless 4:4:4**, 1920×1080, **30 FPS** |
| Size | 100 reference videos, 7-10s each; 1,600 distorted variants |
| Annotations | **Only crowdsourced video-quality scores** ("which looks better under compression") |
| License | Unclear (email authors) |

**Why disqualified**: **wrong task entirely**. This is a video-compression / quality-assessment dataset. The "ground truth" is subjective opinion scores for compression artifacts, not action descriptions or task completion. Useless for computer-use understanding.

## Sampling strategy (for psai primary)

See [computeruse-data-psai entity](../entities/computeruse-data-psai.md) for the detailed 8-step selection procedure. Summary:

1. Stream metadata, dedupe
2. Filter Difficulty ∈ {Easy, Medium}
3. Filter to tasks with DOM snapshots
4. Sample 10 browser + 10 desktop
5. ffprobe for duration check (< 60s median, < 120s max)
6. Segment or replace any outliers
7. Freeze manifest JSON for reproducibility
8. Download only the selected video files

## License posture

All three viable datasets (psai, AgentNet, UI-Vision) are **MIT-licensed**. Results, samples, and ground truth are all publishable. No hostile licensing on the primary or scale-up paths.

## Connections

- [computeruse-data-psai entity](../entities/computeruse-data-psai.md) — the chosen primary dataset
- [Video tokenization](video-tokenization.md) — why Gemma 4's 60s cap drives clip selection
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — the study that uses this landscape to justify dataset choice

## Open questions

1. **Does computeruse-data-psai include any narrated audio** that Gemini could process separately from the video stream? Would be an interesting differentiator vs Molmo 2 / Gemma 4 (vision-only).
2. **What's the PII filtering story for psai's recorded browser sessions?** Before publishing any specific clip samples, we need clarity on whether users entered real credentials or forms.
3. **Is there a dataset that combines video + pyautogui ground truth**, rather than AgentNet's step-wise PNG + pyautogui + needs-re-encoding situation? That would be the ideal primary — haven't found one.
