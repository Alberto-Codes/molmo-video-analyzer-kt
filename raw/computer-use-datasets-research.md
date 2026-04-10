# Computer-use dataset research

**Source**: research subagent, fetched 2026-04-10. Six candidate datasets surveyed for the VLM comparison study.

## TL;DR

**Use `anaisleila/computer-use-data-psai` for the first pass.** It is the only candidate that ships actual MP4 video files with task-level ground truth, is MIT-licensed, and is fetchable per-file (no need to clone 49 GB). Four of the other five are disqualified as primary: they either don't ship video, require running live VMs, or are solving the wrong problem entirely.

## Per-dataset summary

### 1. computeruse-data-psai (anaisleila/computer-use-data-psai) — **winner**

| Field | Value |
|---|---|
| Size | 3,167 unique tasks (+100 dupes); **49.2 GB total** (videos 16.9 GB, DOM 24.4 GB, parquet 7.87 GB) |
| Format | **MP4**, ~1920×1080, FPS not published (millisecond event timestamps in traces) |
| Clip length | Not published; event traces are task-length (variable, often 30s to minutes) |
| Annotations | Click/keyboard events with (x,y,t) timestamps, DOM HTML snapshots (55.8% coverage), screenshots at key moments (42.6%), reasoning steps (0-25 per task), task descriptions, difficulty labels (Easy 79% / Medium 17% / Hard 4%) |
| License | **MIT** — commercial OK, publishable results |
| Access | `load_dataset("anaisleila/computer-use-data-psai")` for full, or `hf_hub_download` per-file to pull a handful of videos without touching 49 GB |
| Content split | 70% browser, 30% desktop; 294 sites, 173 apps |
| Example task | *"Use the top-right search bar to look up 'privacy policy,' open the Privacy Policy page, extract key info about data collection"* |
| Limitations | 100 duplicates to dedupe, DOM missing for desktop tasks, possible PII on some sites, sites may have drifted since 2025 capture |

**Critical caveat**: clip durations are not published. Before committing to the first N clips, pull 20 random ones and run `ffprobe` to confirm median duration. If medians exceed 60 seconds, we'll need to segment for Gemma 4 (which caps at 60s / 32 frames).

### 2. OSWorld (xlang-ai/OSWorld) — disqualified

| Field | Value |
|---|---|
| Size | 369 tasks across Ubuntu/Windows/macOS — but it's a VM image + eval-script dataset, **not a video corpus** |
| Format | **No pre-recorded videos.** Videos are generated during live agent rollouts against real VMs |
| Annotations | Initial VM state + executable evaluation scripts (task-completion functional checks), not frame-level labels |
| License | Apache 2.0 |
| Access | `git clone` + VM provider (VMware/Docker/AWS/Azure); pre-built VM images via Google Drive |
| Content | LibreOffice, GIMP, Chrome, VS Code, terminal, file manager; work/daily/professional categories |

**Why disqualified**: requires running full VMs to produce clips. Heavy infrastructure footprint. Not compatible with "download 5-30 clips in 30 min". OSWorld is a great **agent benchmark** but not a video corpus we can pull and run VLMs against directly.

### 3. ScreenAgent (niuzaisheng/ScreenAgent) — disqualified

| Field | Value |
|---|---|
| Size | Not published as a single number; train/test sessions by ID |
| Format | **JPG screenshot sequences + JSON**, not MP4. Default env is 1024×768 |
| Annotations | Bilingual (EN/ZH) task descriptions, prompts, model responses (raw + human-corrected), parsed action sequences, image filenames |
| License | Apache 2.0 |
| Access | GitHub repo; HF mirror returned 401 on test |
| Content | File ops, web browsing, gaming, desktop tasks |

**Why disqualified**: screenshot sequences would need to be stitched into videos before VLMs can consume them. Smaller scale, less polished than newer alternatives. Bilingual annotations add noise for English-only eval.

### 4. OpenCUA / AgentNet (xlangai/AgentNet) — runner-up

| Field | Value |
|---|---|
| Size | **22.6K trajectories, ~200 GB**, 200+ apps, Windows/macOS/Ubuntu |
| Format | **PNG screenshots per step**, not MP4. Split zip archives. Discrete state-action steps, not continuous video |
| Annotations | Action trajectories, state-action pairs, **reflective CoT reasoning per step**, accessibility trees, task completion flags, alignment/efficiency scores (0-10), difficulty (1-5), **pyautogui code per action** |
| License | **MIT** |
| Access | `huggingface-cli download xlangai/AgentNet`; requires merging split zips |
| Content | Office (Excel sort), creative (GIMP filters), system settings, multi-app workflows |

**Why runner-up and not primary**: PNG step sequences, not MP4. Would need to re-encode as MP4 at a chosen FPS (1 FPS = 1 step/sec, preserving the natural step pacing) before Molmo 2 / Gemma 4 can consume them. The HF dataset viewer is currently broken (`DatasetGenerationCastError` due to schema mismatch) but direct download works.

Why it's the **natural scale-up path**: the CoT reasoning per step + pyautogui code gives very rich ground truth — we can actually check whether a VLM correctly extracted the action that was performed. Worth adopting after the first pass on psai proves the study methodology works.

### 5. UI-Vision (ServiceNow/ui-vision) — disqualified

| Field | Value |
|---|---|
| Size | 1,464 rows, 784 MB, 83 apps, 8,200+ query-label pairs, 450+ demonstrations |
| Format | **Static images only** (imagefolder/Parquet). Variable resolution 1,020-3,360 px wide. **No video, no FPS** |
| Annotations | Bounding boxes for UI elements, UI labels, action trajectories (click/drag/keyboard), three tasks: Element Grounding, Layout Grounding, Action Prediction |
| License | MIT |
| Access | `load_dataset("ServiceNow/ui-vision")` or git clone — 784 MB downloads in minutes |

**Why disqualified for this study**: not a video dataset. Great for still-frame grounding and the specific tasks it defines, but doesn't exercise Gemma 4's video pipeline or Molmo 2's frame aggregation. **Excellent candidate for a companion STILL-image study** if we wanted to isolate vision-tower quality from temporal reasoning, but not primary here.

### 6. Screen Content Video (videoprocessing.github.io) — disqualified

| Field | Value |
|---|---|
| Size | **100 reference videos, 7-10s each**; 1,600 distorted variants |
| Format | **.mkv lossless, 4:4:4**, 1920×1080, **30 FPS** |
| Clip length | **7-10 seconds** — would fit Gemma 4's 60s cap easily |
| Annotations | Only **crowdsourced subjective video-quality scores** (pairwise "which looks better"). **No click events, no task descriptions, no trajectories.** |
| License | Not stated on page; email authors |
| Access | "Download" link on page, no direct URL shown |
| Content | Slides, code editors, terminals, browsing, spreadsheets, dataviz, gaming |

**Why disqualified**: wrong task entirely. This is a **video-compression / quality-assessment** dataset. No ground truth for "what is the user doing" — the labels are "which of two versions of the same clip looks better under compression". Useless for computer-use understanding. License unclear on top of that.

## Ranked recommendation

1. **computeruse-data-psai** — use for the first pass. MP4, MIT, task-level ground truth, pullable per-file, real screen content.
2. **AgentNet (OpenCUA)** — adopt as the scale-up dataset once the first pass validates methodology. Richer annotations but needs re-encoding.
3. **UI-Vision** — reserve for a follow-up **still-image** study that isolates vision-tower quality from temporal reasoning.
4. **OSWorld, ScreenAgent, Screen Content Video** — skip.

## Clip-selection strategy for first pass

1. Pull `anaisleila/computer-use-data-psai` index via `load_dataset` or direct parquet download
2. Filter to Difficulty ∈ {Easy, Medium} (skip the 4% Hard tail for first pass consistency)
3. Filter to tasks with DOM snapshots (55.8% coverage — gives stronger ground truth for scoring)
4. Sample 10 browser tasks + 10 desktop tasks (balance of 70/30 is already skewed to browser; manually balance for the small sample)
5. Run `ffprobe` on the 20 selected MP4s, confirm median < 60s and max < 120s
6. If any exceed 120s, replace or segment
7. Store the final 20-clip manifest as a parquet or JSON file in `raw/datasets/psai-first-pass/` for reproducibility

## License posture for publishing

All viable datasets (psai, AgentNet, UI-Vision) are **MIT-licensed**. Results, clip samples, and ground truth are all publishable. No hostile licensing on the primary path.

## Sources

- https://huggingface.co/datasets/anaisleila/computer-use-data-psai
- https://github.com/xlang-ai/OSWorld
- https://github.com/niuzaisheng/ScreenAgent
- https://github.com/xlang-ai/OpenCUA
- https://huggingface.co/datasets/xlangai/AgentNet
- https://huggingface.co/datasets/ServiceNow/ui-vision
- https://arxiv.org/abs/2503.15661 (UI-Vision paper)
- https://videoprocessing.github.io/screen-content-dataset
