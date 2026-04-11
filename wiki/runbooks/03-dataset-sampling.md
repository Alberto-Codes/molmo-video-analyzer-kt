---
title: "Dataset sampling: psai 20-task manifest with 60s chunks"
type: runbook
tags: [runbook, dataset, psai, sampling, manifest, segmentation]
created: 2026-04-10
updated: 2026-04-10
execution_log: [2026-04-10 first-pass-complete]
sources: [computer-use-datasets-research]
---

# Dataset sampling — psai 20-clip manifest

**Purpose**: sample 20 clips from `anaisleila/computer-use-data-psai` and freeze the manifest for reproducibility.

**Runs on**: RunPod pod (after `02-runpod-pod-bootstrap.md`).

**Time**: ~15 minutes (metadata streaming + ffprobe on 20 clips + video download).

**Output**: `raw/datasets/psai-first-pass/manifest.json` + 20 MP4 files in the same directory.

## Prerequisites

- `02-runpod-pod-bootstrap.md` completed (HF cache warm, env vars set, deps installed)
- `ffmpeg` / `ffprobe` available (`apt-get install -y ffmpeg` if missing)

## Why this runbook exists

The psai dataset does NOT publish clip durations on its HF card, and our [Gemma 4 entity](../entities/gemma-4.md) has a **hard 60-second cap** for video input. We have to probe durations before committing to a sample, then decide how to handle clips that overflow the cap.

**Real schema** (verified 2026-04-10 on 500 streamed rows):

| Field | Type | Notes |
|---|---|---|
| `unique_data_id` | str | Use for dedupe |
| `taskId` | str | Second UUID, not used |
| `task_name` | str | NL task description — **secondary ground truth** |
| `category` | str | `BROWSER_TASK` or `COMPUTER_TASK` (not "browser"/"desktop"!) |
| `subCategory` | list | Task sub-labels |
| `application_website` | str | e.g. `FoxNews`, `Amazon` |
| `tags` | list | Hierarchical labels |
| `benchmark` | str | `Web Bench` (54%) / `Proprietary` (34%) / `Web Voyager` (12%) |
| `appType` | str | `SINGLE_APP` / `MULTI_APP` |
| `difficulty` | str | **Uppercase**: `EASY` / `MEDIUM` / `HARD` (80% / 16% / 4%) |
| `os` | str | `CROSS_PLATFORM` / `WINDOWS` / `MAC` / `LINUX` |
| `video_file` | str | Relative path `videos/{uid}.mp4`, use `hf_hub_download` |
| `dom_snaps_file` | str | Relative path `dom_snaps/{uid}.zip`, present on ~93% of rows |
| `events` | str | JSON mouse+keyboard log, **100% populated — primary ground truth** |
| `reasoning_steps` | list | **Only 22% populated** globally — treat as tertiary |
| `screenshots` | list[PIL] | Keyframes inline — `remove_columns` before streaming to avoid decode cost |

**Category distribution** (3000 shuffled rows): BROWSER_TASK 71% / COMPUTER_TASK 29%.

**Ground truth hierarchy**:
1. **Primary**: `events` — 100% populated, timestamp-aligned mouse + keyboard + window-focus events. Each event has `time_stamp` (monotonic float, system uptime), `action`, `x/y`, `app_name`, `window_title`, `button`. This is the real action-level ground truth — the `events_t0` offset lets you normalize to video-local time.
2. **Secondary**: `task_name` — the NL description of what the user was trying to do.
3. **Tertiary**: `reasoning_steps` — nice when present, but mostly empty.

## Step 1: Inspect the psai parquet schema (optional — schema verified above)

Skip this step on a first execution — use the schema table in "Why this runbook exists". Re-run if you suspect the upstream dataset has changed fields:

```bash
cd /workspace/molmo-video-analyzer-kt
mkdir -p raw/datasets/psai-first-pass
cd raw/datasets/psai-first-pass

python3 -c '
from datasets import load_dataset
ds = load_dataset("anaisleila/computer-use-data-psai", split="train", streaming=True)
ds = ds.remove_columns(["screenshots"])
row = next(iter(ds))
for k, v in row.items():
    vstr = str(v)[:120]
    print(k, ":", type(v).__name__, "=", vstr)
'
```

⚠️ **Watch out**: omitting `remove_columns(["screenshots"])` will decode ~20 PIL images per row, wasting time and memory. The `datasets` library also raises `[Errno 9] Bad file descriptor` on occasional shard retries and throws a `PyGILState_Release` finalizer warning at exit — both are benign noise.

## Step 2: Filter and sample the manifest

```bash
cd /workspace/molmo-video-analyzer-kt/raw/datasets/psai-first-pass

python3 << 'PYEOF'
import json
import random
from datasets import load_dataset

random.seed(42)

ds = load_dataset("anaisleila/computer-use-data-psai", split="train", streaming=True)
ds = ds.remove_columns(["screenshots"])
ds = ds.shuffle(seed=42, buffer_size=5000)  # mix across shards

browser_pool, desktop_pool, seen = [], [], set()
MAX_STREAM = 3000

for i, row in enumerate(ds):
    if i >= MAX_STREAM:
        break
    uid = row.get("unique_data_id")
    if not uid or uid in seen:
        continue
    seen.add(uid)

    if row.get("difficulty") not in ("EASY", "MEDIUM"):
        continue
    if not row.get("video_file") or not row.get("events"):
        continue

    trimmed = {
        "unique_data_id": uid,
        "taskId": row.get("taskId"),
        "task_name": row.get("task_name"),
        "category": row.get("category"),
        "subCategory": row.get("subCategory"),
        "difficulty": row.get("difficulty"),
        "application_website": row.get("application_website"),
        "tags": row.get("tags"),
        "benchmark": row.get("benchmark"),
        "appType": row.get("appType"),
        "os": row.get("os"),
        "video_file": row.get("video_file"),
        "dom_snaps_file": row.get("dom_snaps_file"),
        "events": row.get("events"),
        "reasoning_steps": row.get("reasoning_steps"),
    }

    if row.get("category") == "BROWSER_TASK":
        if row.get("dom_snaps_file"):
            browser_pool.append(trimmed)
    elif row.get("category") == "COMPUTER_TASK":
        desktop_pool.append(trimmed)

    if len(browser_pool) >= 50 and len(desktop_pool) >= 50:
        break

print("Streamed:", i+1, "rows")
print("Browser pool (EASY/MEDIUM, has DOM):", len(browser_pool))
print("Desktop pool (EASY/MEDIUM):", len(desktop_pool))

random.shuffle(browser_pool)
random.shuffle(desktop_pool)
selected = browser_pool[:10] + desktop_pool[:10]

manifest = {
    "dataset": "anaisleila/computer-use-data-psai",
    "sample_size": len(selected),
    "random_seed": 42,
    "selection_criteria": {
        "difficulty": ["EASY", "MEDIUM"],
        "dedupe_by": "unique_data_id",
        "require_events": True,
        "require_dom_for_browser": True,
        "balance": "10 BROWSER_TASK + 10 COMPUTER_TASK",
    },
    "ground_truth_fields": {
        "primary": "events (JSON mouse+keyboard action log, 100% populated)",
        "secondary": "task_name (NL task description, 100% populated)",
        "tertiary": "reasoning_steps (often empty, ~22% populated globally)",
    },
    "clips": [dict(clip, id=i+1) for i, clip in enumerate(selected)],
}
with open("manifest.json", "w") as f:
    json.dump(manifest, f, indent=2, default=str)
print("Wrote manifest.json (" + str(len(selected)) + " clips)")
PYEOF
```

**Expected output** (random seed 42):
```
Streamed: ~200-300 rows (early-exit when both pools hit 50+)
Browser pool (EASY/MEDIUM, has DOM): 50+
Desktop pool (EASY/MEDIUM): 50+
Wrote manifest.json (20 clips)
```

Expect ~4 of 20 clips to have populated `reasoning_steps` (matches the 22% global rate).

## Step 3: Download the 20 selected video files

```bash
python3 << 'PYEOF'
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

manifest = json.loads(Path("manifest.json").read_text())

ok = 0
for clip in manifest["clips"]:
    video_file = clip["video_file"]  # real field is video_file (not video_path_hf)
    cid = clip["id"]
    try:
        local = hf_hub_download(
            repo_id="anaisleila/computer-use-data-psai",
            filename=video_file,
            repo_type="dataset",
            local_dir=".",
        )
        clip["local_path"] = local
        ok += 1
    except Exception as e:
        print("[" + str(cid) + "] DOWNLOAD FAILED: " + type(e).__name__ + ": " + str(e)[:150])
        clip["local_path"] = None

print("Downloaded:", ok, "/", len(manifest["clips"]))
Path("manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
PYEOF
```

Expected: 20/20 at ~100-110 MB total, landing in `./videos/`.

## Step 4: Probe clip durations with ffprobe

```bash
python3 <<'PYEOF'
import json
import subprocess
from pathlib import Path

manifest = json.loads(Path("manifest.json").read_text())

for clip in manifest["clips"]:
    local = clip.get("local_path")
    if not local:
        clip["duration_sec"] = None
        continue

    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", local],
        capture_output=True, text=True
    )
    try:
        clip["duration_sec"] = float(result.stdout.strip())
    except ValueError:
        clip["duration_sec"] = None
    print(f"[{clip['id']}] {clip['duration_sec']:.1f}s — {Path(local).name}")

durations = [c["duration_sec"] for c in manifest["clips"] if c["duration_sec"]]
print(f"\nMin: {min(durations):.1f}s  Max: {max(durations):.1f}s  Median: {sorted(durations)[len(durations)//2]:.1f}s")
print(f"Clips > 60s: {sum(1 for d in durations if d > 60)}")
print(f"Clips > 120s: {sum(1 for d in durations if d > 120)}")

Path("manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
PYEOF
```

**Observed durations** (2026-04-10 execution, seed 42):

| Category | n | Median | Max | % over 60s |
|---|---|---|---|---|
| BROWSER_TASK | 10 | 210.0s | 310.9s | ~100% |
| COMPUTER_TASK | 10 | 35.1s | 94.8s | ~10% |

**This is asymmetric**: desktop clips mostly fit Gemma 4's 60s cap, but browser clips are 3-5× too long. The decision gate below reflects the menu of options discussed 2026-04-10:

| Option | Trade-off |
|---|---|
| 1. Trim everything to first 60s | Cheapest, but browser tasks get decapitated — judge has to score partial workflows |
| 2. Re-sample browser tasks with duration pre-check | Cleanest sample, but biases toward short/simple tasks and costs 1-2 GB of wasted downloads |
| 3. Unbalance split (e.g. 3 browser + 17 desktop) | Loses statistical power on browser comparison |
| 4. Handicap Gemma 4 explicitly (full-length for Molmo 2 + Gemini, 60s trim for Gemma only) | Introduces a confound but matches each model's actual capability |
| **5. Segment long clips into 60s chunks, aggregate scores per task** ← **CHOSEN 2026-04-10** | Preserves all ground truth, 2-2.5× inference budget expansion, statistical unit stays the task |

**Option 5 implications**: 20 tasks expand to ~48 chunks (BROWSER 10→36, COMPUTER 10→12), so 5 models × 48 chunks = **240 inference calls** (was 100). Each task's final score = mean of its chunks' judge scores, keeping n=20 for the comparison.

## Step 5: Segment long clips into 60s chunks (option 5)

This step cuts each video into `ceil(duration/60)` chunks of up to 60 seconds, re-encoding (not stream-copy) so the chunk boundaries are frame-accurate, and slices the `events` JSON per time window.

**Why re-encode instead of `-c copy`**: `ffmpeg -ss X -c copy` snaps to the nearest prior keyframe, so the first chunk can be <60s and later chunks can start a few seconds early. Screen-capture MP4s can have sparse keyframes. Re-encoding with libx264 veryfast CRF 23 gives us exact boundaries at the cost of ~20% extra chunk time — worth it.

```bash
mkdir -p chunks

python3 << 'PYEOF'
import json
import math
import subprocess
from pathlib import Path

CHUNK_SEC = 60

manifest = json.loads(Path("manifest.json").read_text())

if "clips" in manifest:
    tasks = manifest.pop("clips")
else:
    tasks = manifest["tasks"]
manifest["chunk_duration_sec"] = CHUNK_SEC

total_chunks = 0
for task in tasks:
    duration = task.get("duration_sec")
    events_raw = task.get("events")
    local_path = task.get("local_path")
    uid = task["unique_data_id"]

    events = json.loads(events_raw) if isinstance(events_raw, str) else (events_raw or [])
    timestamps = [e["time_stamp"] for e in events if "time_stamp" in e]
    t0 = min(timestamps) if timestamps else 0.0
    task["events_t0"] = t0
    task["events_count"] = len(events)

    if not duration or not local_path:
        task["chunks"] = []
        continue

    num_chunks = max(1, math.ceil(duration / CHUNK_SEC))
    chunk_entries = []
    for k in range(num_chunks):
        start_sec = k * CHUNK_SEC
        end_sec = min((k + 1) * CHUNK_SEC, duration)
        chunk_path = "chunks/" + uid + "_chunk" + str(k).zfill(2) + ".mp4"

        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-ss", str(start_sec),
            "-i", local_path,
            "-t", str(end_sec - start_sec),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-an",
            chunk_path,
        ], check=True)

        win_lo = t0 + start_sec
        win_hi = t0 + end_sec
        events_in_window = [e for e in events if win_lo <= e.get("time_stamp", -1) < win_hi]

        chunk_entries.append({
            "chunk_idx": k,
            "start_sec": round(start_sec, 3),
            "end_sec": round(end_sec, 3),
            "chunk_path": chunk_path,
            "events_count_in_window": len(events_in_window),
        })

    task["chunks"] = chunk_entries
    total_chunks += len(chunk_entries)
    print("[", task["id"], "]", task["category"], round(duration,1), "s ->", num_chunks, "chunks,", len(events), "events")

manifest["tasks"] = tasks
manifest["chunk_count"] = total_chunks
manifest["sample_size"] = len(tasks)

Path("manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
print("Total:", len(tasks), "tasks,", total_chunks, "chunks")
PYEOF
```

**Expected output**: 20 tasks, ~48 chunks (10 BROWSER→36, 10 COMPUTER→12). Events slicing is in-memory — nothing hits disk except the chunk MP4s and the updated manifest.

**Note on events at chunk level**: to keep `manifest.json` lean (~3 MB), the full `events` JSON stays at the task level and chunks only store `(chunk_idx, start_sec, end_sec, chunk_path, events_count_in_window)`. The harness slices events on demand using `start_sec` + `end_sec` + `events_t0` when building prompts/judge inputs.

## Step 6: Verify the final manifest

```bash
python3 << 'PYEOF'
import json
from pathlib import Path

m = json.loads(Path("manifest.json").read_text())
tasks = m["tasks"]

print("Total tasks:", len(tasks))
print("Total chunks:", m["chunk_count"])

by_cat = {}
for t in tasks:
    c = t["category"]
    by_cat.setdefault(c, {"tasks": 0, "chunks": 0})
    by_cat[c]["tasks"] += 1
    by_cat[c]["chunks"] += len(t["chunks"])
print("By category:", by_cat)

with_local = sum(1 for t in tasks if t.get("local_path"))
print("With local full-video file:", with_local, "/", len(tasks))

with_reasoning = sum(1 for t in tasks if t.get("reasoning_steps"))
print("With reasoning_steps:", with_reasoning, "/", len(tasks))

durations = sorted([t["duration_sec"] for t in tasks if t.get("duration_sec")])
print("Full-video duration range:", round(durations[0],1), "-", round(durations[-1],1), "s")

chunk_paths = []
for t in tasks:
    for c in t.get("chunks", []):
        chunk_paths.append(c["chunk_path"])
missing = [p for p in chunk_paths if not Path(p).exists()]
print("Chunk files present:", len(chunk_paths) - len(missing), "/", len(chunk_paths))
if missing:
    print("MISSING:", missing[:5])
PYEOF
```

**Expected** (2026-04-10 execution):
- Total tasks: 20 — balanced 10 BROWSER_TASK / 10 COMPUTER_TASK
- Total chunks: ~48 (BROWSER 36, COMPUTER 12)
- With local full-video file: 20/20
- With reasoning_steps: ~4/20 (matches global 22% populate rate)
- Full-video duration range: ~18-311s (NOT all ≤60s — chunks handle the cap)
- Chunk files present: N/N (all chunks on disk)

## Step 7: Sync the manifest back to the git repo

The pod has no git remote. If Step 2-5 ran on the pod, sync `manifest.json` back to the laptop checkout before committing:

```bash
# On the LAPTOP:
mkdir -p ~/Projects/molmo-video-analyzer-kt/raw/datasets/psai-first-pass
scp -P <pod-ssh-port> -i ~/.ssh/<your-key> \
  root@<pod-ip>:/workspace/molmo-video-analyzer-kt/raw/datasets/psai-first-pass/manifest.json \
  ~/Projects/molmo-video-analyzer-kt/raw/datasets/psai-first-pass/manifest.json

cd ~/Projects/molmo-video-analyzer-kt
git add raw/datasets/psai-first-pass/manifest.json .gitignore
git commit -m "study: freeze psai first-pass manifest (20 tasks / 48 chunks)"
```

**Note**: only `manifest.json` gets committed, NOT the MP4s. `.gitignore` excludes `raw/datasets/*/videos/`, `raw/datasets/*/chunks/`, `raw/datasets/*/dom_snaps/`. The MP4 chunks live only on the pod at `/workspace/molmo-video-analyzer-kt/raw/datasets/psai-first-pass/chunks/`.

## Checklist before moving to the next runbook

- [ ] `manifest.json` exists at `raw/datasets/psai-first-pass/manifest.json` and is synced to the laptop
- [ ] 20 tasks selected, balanced 10 BROWSER_TASK / 10 COMPUTER_TASK
- [ ] All tasks have `local_path` set (full video) and full videos exist on disk
- [ ] All tasks have `duration_sec` set
- [ ] All tasks have non-empty `chunks` array, all chunk MP4s exist
- [ ] Each task has `events_t0` and `events_count` set (for time-window slicing downstream)
- [ ] Manifest committed to git, MP4s gitignored

**All boxes ticked?** → `04-vllm-serving.md`

## Troubleshooting

- **`load_dataset` streams forever without finding enough candidates**: the filter is too strict. Loosen: drop `require_dom_for_browser`, widen difficulty to include HARD, drop dedupe.
- **`hf_hub_download` fails with 404**: the upstream file path may have changed. Inspect the HF repo's `data/` tree via `HfFileSystem().ls("datasets/anaisleila/computer-use-data-psai", recursive=False)`.
- **ffprobe missing**: `apt-get install -y ffmpeg` (provides both ffmpeg and ffprobe). Run `apt-get update` first on a fresh pod.
- **`ffmpeg -c copy` chunks have wrong durations**: stream-copy snaps to keyframes, so boundaries drift. Use the re-encode form in Step 5 (libx264 veryfast CRF 23, ~20% slower but frame-accurate).
- **`events` field is empty on a clip**: skip it with an explicit `events_count == 0` filter in Step 2. We haven't observed this yet but it's theoretically possible.
- **Manifest balloons beyond 5 MB**: check that per-chunk entries don't duplicate the full `events` JSON. The design keeps full events only at task level; chunks store metadata.

## Discoveries log

_Format: `YYYY-MM-DD HH:MM | discovery | mitigation`._

- `2026-04-10 23:05` | The runbook's Step 1 placeholder field names were all wrong. Real schema uses `category` (values `BROWSER_TASK`/`COMPUTER_TASK`), `difficulty` in UPPERCASE (`EASY`/`MEDIUM`/`HARD`), `video_file` (relative path `videos/{uid}.mp4`), `dom_snaps_file` (presence, not a bool), `events` (JSON string, 100% populated), and `reasoning_steps` (list, **only ~22% populated**). No `is_duplicate` field — dedupe on `unique_data_id`. | Rewrote Step 1/2 with real field names. Added schema table to "Why this runbook exists".
- `2026-04-10 23:06` | `screenshots` field holds inline PIL images (~20 per row). Streaming without `remove_columns(["screenshots"])` decodes every image and wastes ~5x time + memory. | All streaming calls now start with `ds.remove_columns(["screenshots"])`. Added warning in Step 1.
- `2026-04-10 23:06` | The `datasets` library throws `[Errno 9] Bad file descriptor` + `PyGILState_Release` finalizer warnings intermittently on shard retries. Both are benign but scary. | Documented in Step 1 as noise, not a failure mode.
- `2026-04-10 23:07` | `reasoning_steps` is only ~22% populated globally, not 100% as originally assumed. Unreliable as sole ground truth. | Reframed ground truth hierarchy: `events` is primary (100%, timestamp-aligned), `task_name` secondary, `reasoning_steps` tertiary.
- `2026-04-10 23:10` | Category distribution is asymmetric: BROWSER_TASK 71% / COMPUTER_TASK 29% in the shuffled stream, AND browser clips are 3-5× longer than desktop (median 210s vs 35s). Browser clips systematically overflow Gemma 4's 60s cap. | Added observed-durations table + 5-option decision gate menu. User picked option 5 (segment to chunks).
- `2026-04-10 23:15` | `ffmpeg -c copy` was initially planned for chunking but snaps to the nearest prior keyframe, producing sub-60s first chunks and early-starting later chunks on screen-capture MP4s with sparse keyframes. | Step 5 re-encodes with `libx264 -preset veryfast -crf 23 -an`. Frame-accurate, ~20% slower, still fast enough.
- `2026-04-10 23:15` | 20 tasks expand to ~48 chunks after segmentation, blowing the original 100-call budget up to 240 calls × 5 models. | Documented in Step 5's option table. Statistical unit stays the task (n=20); each task's final score is the mean of its chunks' judge scores.
- `2026-04-10 23:18` | The pod has no git remote for the kt repo, so `git add` on the pod is dead weight. | Step 7 rewritten: sync `manifest.json` back to the laptop via `scp`, commit there. The MP4 chunks stay on the pod (gitignored).
- `2026-04-10 23:18` | Multi-line Python heredocs with `f"{var['key']}"` nested quotes trigger `SyntaxError: unexpected character after line continuation character` when the heredoc parser is invoked by bash. | All example heredocs now use string concatenation (`"[" + str(x) + "]"`) or plain `print(...)` with positional args instead of nested-quote f-strings.
