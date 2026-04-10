---
title: "computeruse-data-psai"
type: entity
tags: [dataset, computer-use, psai, mp4, mit-license, primary-study-dataset]
created: 2026-04-10
updated: 2026-04-10
verified_via_first_execution: 2026-04-10
sources: [computer-use-datasets-research]
---

# computeruse-data-psai

**The primary dataset for the VLM computer-use comparison study.** Alone among the six candidates surveyed, it ships actual MP4 video files with task-level ground truth and is MIT-licensed. Fetchable per-file, so we don't have to pull 49 GB to get started.

**HF**: [`anaisleila/computer-use-data-psai`](https://huggingface.co/datasets/anaisleila/computer-use-data-psai)
**License**: MIT (commercial OK, results publishable)
**Schema verified**: 2026-04-10 via first runbook 03 execution (500-row streamed inspection)

## Shape

| Field | Value |
|---|---|
| **Total size** | ~50 GB (videos + DOM snapshots + parquet) |
| **Video format** | MP4, ~1920×1080 |
| **FPS** | Not published — varies by recording session |
| **Clip duration** | **Asymmetric by category**: BROWSER median 210s / max 310s (sample n=10), COMPUTER median 35s / max 95s (sample n=10) — most browser clips violate Gemma 4's 60s cap and need segmentation |
| **Content split** | **71% `BROWSER_TASK` / 29% `COMPUTER_TASK`** (not 70/30 as previously cited) |
| **Difficulty labels** | **EASY 80% / MEDIUM 16% / HARD 4%** (uppercase — not "Easy/Medium/Hard") |
| **Source mix** | Aggregated from three benchmarks: **Web Bench 54% / Proprietary 34% / Web Voyager 12%** |
| **DOM coverage** | ~93% of rows have `dom_snaps_file` populated (on our 500-row sample) |
| **`reasoning_steps` populated** | **Only ~22% of rows** (111/500 on our sample) — unreliable as sole ground truth |
| **Access** | `load_dataset(streaming=True)` + `remove_columns(["screenshots"])` then `hf_hub_download` per-file |

## Verified parquet schema (2026-04-10)

| Field | Type | Notes |
|---|---|---|
| `unique_data_id` | str | UUID — use for dedupe (there is **no `is_duplicate` field**) |
| `taskId` | str | Second UUID, not needed |
| `task_name` | str | NL task description — **secondary ground truth** |
| `category` | str | `BROWSER_TASK` or `COMPUTER_TASK` (not "browser"/"desktop") |
| `subCategory` | list | Task sub-labels |
| `application_website` | str | e.g. `FoxNews`, `Amazon` |
| `tags` | list | Hierarchical labels |
| `benchmark` | str | `Web Bench` / `Proprietary` / `Web Voyager` |
| `appType` | str | `SINGLE_APP` / `MULTI_APP` |
| `difficulty` | str | Uppercase: `EASY` / `MEDIUM` / `HARD` |
| `os` | str | `CROSS_PLATFORM` / `WINDOWS` / `MAC` / `LINUX` |
| `video_file` | str | Relative path `videos/{unique_data_id}.mp4` |
| `dom_snaps_file` | str | Relative path `dom_snaps/{unique_data_id}.zip` (presence = has DOM, no boolean flag) |
| `events` | str | JSON mouse+keyboard log, **100% populated** — this is the real ground truth |
| `reasoning_steps` | list | NL step descriptions, **~22% populated** |
| `screenshots` | list[PIL] | Keyframes inline — `remove_columns` before streaming, otherwise decode is ~5× slowdown |
| `metadata` | str | JSON with system info (OS, machine, release) |
| `completedAt` | str | Timestamp of recording |
| `requires_login` | str | `"yes"`/`"no"` (string, not bool) |
| `videoSize` | str | Often empty |

## Annotations (what the ground truth actually gives you)

**Ground truth hierarchy** (post-verification):

1. **Primary — `events`** (100% populated): timestamp-aligned mouse + keyboard + window-focus log. Each event has `time_stamp` (monotonic float, system-uptime-style — NOT Unix epoch), `action` (`move` / `click` / `key` / `window_focus` / ...), `x`, `y`, `button`, `pressed`, `app_name`, `window_title`, `exe_name`, `pid`. Timestamp span matches video duration within ~0.3s on the sample we checked. For time-window slicing, compute `t0 = min(event.time_stamp)` and normalize by subtracting `t0`.
2. **Secondary — `task_name`** (100% populated): single-sentence NL description of what the user was instructed to do.
3. **Tertiary — `reasoning_steps`** (only ~22% populated): list of NL step descriptions. Nice when present, but you can't rely on it.
4. **Supporting — `dom_snaps_file`** (~93% of rows): DOM HTML snapshot zip for browser tasks, strongest per-frame truth for anything that depends on readable element structure.

**`reasoning_steps` was originally assumed to be the primary ground truth**; the verification disproved that. Treat it as a nice-to-have enrichment signal, not a required column.

## Representative task

> *"Use the top-right search bar to look up 'privacy policy,' open the Privacy Policy page, extract key information about data collection practices."*

This is the right shape for the study: a multi-step goal with clear sub-actions (search → open page → read), verifiable against click events (did the VLM correctly identify the search bar interaction?) and against the reasoning steps (did the VLM understand the overall goal?).

## Known limitations

- **No `is_duplicate` field** — dedupe on `unique_data_id`. Duplicate rate in our sample was 0 out of ~200 streamed (but the global rate is unverified).
- **DOM missing on ~7% of rows** — `dom_snaps_file` is absent on a minority of browser tasks and (naturally) on all computer tasks.
- **`reasoning_steps` only ~22% populated** — can't be the only ground truth source.
- **Possible PII** on some sites — filter or redact before publishing specific clip samples.
- **Site drift** — sites may have changed since the 2025 capture; recorded clicks are still valid as visual events but the target pages may no longer exist.
- **Browser clips are 3-5× longer than Gemma 4's 60s cap** — median 210s. This is the biggest first-pass issue; segmentation is mandatory for any cross-model comparison that includes Gemma 4.
- **`screenshots` field decodes inline** — `load_dataset(streaming=True)` materializes PIL images on every row unless you explicitly `remove_columns(["screenshots"])` first.
- **Sharded download retries** — `datasets` occasionally throws `[Errno 9] Bad file descriptor` on shard retry; benign, ignore.

## Clip selection strategy for first study pass

The full procedure lives in [runbook 03 — dataset sampling](../runbooks/03-dataset-sampling.md). Summary:

1. Stream metadata via `load_dataset(streaming=True).remove_columns(["screenshots"]).shuffle(seed=42, buffer_size=5000)` — shuffle is essential because the parquet shards are sorted and the first ~500 rows are all `BROWSER_TASK / EASY`.
2. Dedupe on `unique_data_id`.
3. Filter `difficulty in ("EASY", "MEDIUM")`.
4. Filter `events` populated (require primary ground truth).
5. For `BROWSER_TASK`: require `dom_snaps_file`.
6. Shuffle candidate pools, pick 10 from each category.
7. Download selected `video_file`s via `hf_hub_download`.
8. `ffprobe` durations.
9. **Segment long clips into 60s chunks** (option 5 from the runbook's 5-option decision gate). Re-encode with `libx264 veryfast crf 23` — stream-copy drifts on sparse-keyframe screen captures.
10. Slice `events` JSON per chunk time window using `events_t0` + `start_sec` + `end_sec`.
11. Freeze `manifest.json` with full events only at task level (per-chunk entries carry just metadata).

**First-pass sample shape** (executed 2026-04-10): 20 tasks → 48 chunks. 10 `BROWSER_TASK` tasks → 36 chunks (median 3.6 chunks each). 10 `COMPUTER_TASK` tasks → 12 chunks (median 1.2 chunks each).

### Why this sample shape

- **N=20 tasks**: large enough to see patterns, small enough to hand-inspect. Remains the statistical unit — each task's final score is the mean of its chunks.
- **Difficulty filter (EASY + MEDIUM)**: covers 96% of the corpus; HARD is the 4% edge-case tail.
- **DOM filter for browser only**: stronger DOM ground truth for the tasks where it exists; desktop tasks don't have DOM anyway.
- **Balanced 10/10 split**: 71/29 is the natural distribution; manually balance so desktop isn't just 6 clips.
- **60s chunking instead of 60s trimming**: preserves all ground truth at the cost of 2.4× inference budget (240 calls vs 100). Trade-off documented in the runbook's decision gate.

## Access pattern

### Sample 20 tasks without cloning 49 GB (verified 2026-04-10)

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download

ds = load_dataset("anaisleila/computer-use-data-psai", split="train", streaming=True)
ds = ds.remove_columns(["screenshots"])          # critical: avoid inline PIL decode
ds = ds.shuffle(seed=42, buffer_size=5000)        # critical: shards are sorted, first 500 rows are all BROWSER_TASK/EASY

selected = []
seen = set()
for row in ds:
    uid = row.get("unique_data_id")
    if not uid or uid in seen:
        continue
    seen.add(uid)
    if row.get("difficulty") not in ("EASY", "MEDIUM"):
        continue
    if not row.get("video_file") or not row.get("events"):
        continue
    if row.get("category") == "BROWSER_TASK" and not row.get("dom_snaps_file"):
        continue
    selected.append(row)
    if len(selected) >= 20:
        break

for row in selected:
    hf_hub_download(
        repo_id="anaisleila/computer-use-data-psai",
        filename=row["video_file"],
        repo_type="dataset",
        local_dir="raw/datasets/psai-first-pass/",
    )
```

Pattern: **metadata streaming with `remove_columns` + shuffled sampling + selective file download**. The `remove_columns(["screenshots"])` and `shuffle(buffer_size=5000)` are both non-obvious and both mandatory on this dataset.

## Connections

- [Computer-use datasets landscape](../concepts/computer-use-datasets-landscape.md) — survey of all six candidates and why this one won
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — the study that uses this dataset
- [Video tokenization](../concepts/video-tokenization.md) — why the 60s cap matters for Gemma 4 but not Molmo 2 / Gemini
- [Gemma 4 entity](gemma-4.md) — the model that sets the 60s / 32-frame upper bound

## Open questions

1. ~~**Exact parquet schema**~~ — **ANSWERED 2026-04-10.** Real field names captured in the Verified parquet schema table above.
2. **Actual clip duration distribution across the full corpus** — our sample (n=20) gives browser median 210s / desktop median 35s, but that's a small slice. A 100-200 sample ffprobe pass would be needed to trust the distribution. **Partially answered**: the asymmetry is directionally real even on n=20.
3. **PII filter**: does the dataset include any pre-computed PII flags, or do we need our own? For published samples, conservative filtering is still required.
4. ~~**Reasoning step format**~~ — **PARTIALLY ANSWERED.** They're free-form text lists, but only ~22% of rows have them populated at all — treat as nice-to-have, not required.
5. **Click coordinates**: `events[i].x` / `events[i].y` appear to be in screen pixel space (values up to ~1467 × ~601 observed). Need to confirm whether they're always 1920×1080 or whether resolution varies. Affects how we compare Molmo 2's normalized (0-1000) pointing output against ground truth.
6. **New** — `time_stamp` field uses monotonic system-uptime-style floats (e.g. `1655295.58`), not Unix epoch. The range is relative within a single recording session. Need to document this clearly when writing downstream tooling since the absolute values are meaningless.
7. **New** — is `benchmark` aggregation stable? Our 500-row sample had 54/34/12 across Web Bench / Proprietary / Web Voyager. If the distribution skews by difficulty (e.g. HARD tasks are mostly Proprietary), that would bias any difficulty-stratified analysis.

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
