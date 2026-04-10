---
title: "Dataset sampling: psai 20-clip manifest"
type: runbook
tags: [runbook, dataset, psai, sampling, manifest]
created: 2026-04-10
updated: 2026-04-10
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

The psai dataset does NOT publish clip durations on its HF card, and our [Gemma 4 entity](../entities/gemma-4.md) has a **hard 60-second cap** for video input. We have to probe durations before committing to a sample. Parquet field names are **not verified** — the concept page has placeholders (`difficulty`, `dom_available`, etc.) but the real schema may differ. Step 1 inspects the schema before the sampling loop runs.

## Step 1: Inspect the psai parquet schema

```bash
cd /workspace/molmo-video-analyzer-kt
mkdir -p raw/datasets/psai-first-pass
cd raw/datasets/psai-first-pass

python3 <<'EOF'
from datasets import load_dataset
ds = load_dataset("anaisleila/computer-use-data-psai", split="train", streaming=True)
row = next(iter(ds))
print("Available fields:")
for k, v in row.items():
    vstr = str(v)
    if len(vstr) > 80:
        vstr = vstr[:80] + "..."
    print(f"  {k}: {type(v).__name__} = {vstr}")
EOF
```

**Expected**: a list of 10-30 field names with types and sample values.

**What to look for**:
- A field that identifies browser vs desktop tasks (maybe `task_type`, `category`, `domain`)
- A field that identifies difficulty (maybe `difficulty`, `hardness`, `level`)
- A field that identifies duplicates (maybe `is_duplicate`, `hash`, `unique_id`)
- A field with the video URL or local path (maybe `video_path`, `video_url`, `video`)
- A field with DOM snapshot availability (maybe `dom_available`, `has_dom`, `dom`)
- A field with reasoning steps (maybe `reasoning_steps`, `steps`, `annotations`)

**Record the actual field names** and update the sampling script in Step 3 accordingly.

## Step 2: Filter and sample the manifest

**Adjust the field names in this script** based on what Step 1 revealed. The script below uses placeholder names from our wiki research — they WILL need to be replaced.

```bash
python3 <<'PYEOF'
import json
import random
from datasets import load_dataset

# PLACEHOLDER field names — UPDATE AFTER STEP 1
FIELD_TASK_TYPE = "task_type"        # maybe: category, domain
FIELD_DIFFICULTY = "difficulty"       # maybe: hardness, level
FIELD_DUPLICATE = "is_duplicate"      # maybe: hash, unique_id
FIELD_VIDEO = "video_path"            # maybe: video_url, video
FIELD_DOM = "dom_available"           # maybe: has_dom, dom
FIELD_REASONING = "reasoning_steps"   # maybe: steps, annotations

random.seed(42)  # reproducibility

ds = load_dataset("anaisleila/computer-use-data-psai", split="train", streaming=True)

browser_candidates = []
desktop_candidates = []

for row in ds:
    # Dedupe
    if row.get(FIELD_DUPLICATE):
        continue

    # Filter to Easy + Medium difficulty
    difficulty = row.get(FIELD_DIFFICULTY)
    if difficulty not in ("Easy", "Medium", "easy", "medium"):
        continue

    task_type = row.get(FIELD_TASK_TYPE)
    has_dom = row.get(FIELD_DOM)

    if task_type in ("browser", "Browser", "web"):
        if has_dom:  # browser tasks with DOM are strongest ground truth
            browser_candidates.append(row)
    elif task_type in ("desktop", "Desktop", "app"):
        desktop_candidates.append(row)

    # Early-exit once we have enough pool
    if len(browser_candidates) >= 50 and len(desktop_candidates) >= 50:
        break

print(f"Browser candidates: {len(browser_candidates)}")
print(f"Desktop candidates: {len(desktop_candidates)}")

random.shuffle(browser_candidates)
random.shuffle(desktop_candidates)

selected = browser_candidates[:10] + desktop_candidates[:10]
print(f"Selected: {len(selected)} clips")

manifest = {
    "dataset": "anaisleila/computer-use-data-psai",
    "sample_size": len(selected),
    "random_seed": 42,
    "selection_criteria": {
        "difficulty": ["Easy", "Medium"],
        "dedupe": True,
        "require_dom_for_browser": True,
        "balance": "10 browser + 10 desktop",
    },
    "clips": [
        {
            "id": i + 1,
            "task_type": row.get(FIELD_TASK_TYPE),
            "difficulty": row.get(FIELD_DIFFICULTY),
            "video_path_hf": row.get(FIELD_VIDEO),
            "has_dom": row.get(FIELD_DOM),
            "reasoning_steps": row.get(FIELD_REASONING),
            # Add any other fields that are useful as ground truth
        }
        for i, row in enumerate(selected)
    ]
}

with open("manifest.json", "w") as f:
    json.dump(manifest, f, indent=2, default=str)

print("Manifest written to manifest.json")
PYEOF
```

**Expected output**:
```
Browser candidates: 50
Desktop candidates: 50
Selected: 20 clips
Manifest written to manifest.json
```

## Step 3: Download the 20 selected video files

```bash
python3 <<'PYEOF'
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

manifest = json.loads(Path("manifest.json").read_text())

for clip in manifest["clips"]:
    video_path_hf = clip["video_path_hf"]
    # This step depends on the actual schema — video_path may be:
    # (a) a relative path in the HF repo (use hf_hub_download)
    # (b) a full URL (use requests.get)
    # (c) already a local path after load_dataset
    # Adjust accordingly.
    try:
        local = hf_hub_download(
            repo_id="anaisleila/computer-use-data-psai",
            filename=video_path_hf,
            repo_type="dataset",
            local_dir=".",
        )
        clip["local_path"] = local
        print(f"[{clip['id']}] downloaded: {local}")
    except Exception as e:
        print(f"[{clip['id']}] FAILED: {e}")
        clip["local_path"] = None

Path("manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
print("Manifest updated with local paths")
PYEOF
```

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

**Decision gate**:

| Condition | Action |
|---|---|
| Median < 60s and max < 120s | **Proceed** — all clips fit Gemma 4's cap |
| Median < 60s but some > 60s | **Segment the long ones** — see Step 5 |
| Median > 60s | **Re-sample** with a tighter filter (e.g. add `max_duration` to the selection) |

## Step 5: Segment clips > 60 seconds (if needed)

```bash
python3 <<'PYEOF'
import json
import subprocess
from pathlib import Path

manifest = json.loads(Path("manifest.json").read_text())

for clip in manifest["clips"]:
    dur = clip.get("duration_sec")
    if not dur or dur <= 60:
        continue

    # Trim to first 60 seconds
    src = clip["local_path"]
    dst = src.replace(".mp4", "_trimmed60.mp4")

    subprocess.run([
        "ffmpeg", "-y", "-i", src, "-t", "60", "-c", "copy", dst
    ], check=True)

    clip["local_path"] = dst
    clip["duration_sec"] = 60.0
    clip["was_trimmed"] = True
    print(f"[{clip['id']}] trimmed to 60s → {dst}")

Path("manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
PYEOF
```

**Alternative**: instead of trimming, re-sample with `duration_sec < 60` as an additional filter. Trimming is faster if only 2-3 clips need it; re-sampling is cleaner if many clips are long.

## Step 6: Verify the final manifest

```bash
python3 <<'PYEOF'
import json
from pathlib import Path

manifest = json.loads(Path("manifest.json").read_text())

print(f"Total clips: {len(manifest['clips'])}")

by_type = {}
for clip in manifest["clips"]:
    t = clip.get("task_type", "unknown")
    by_type[t] = by_type.get(t, 0) + 1

print("By task_type:", by_type)

with_local = sum(1 for c in manifest["clips"] if c.get("local_path"))
print(f"With local video file: {with_local}/{len(manifest['clips'])}")

with_reasoning = sum(1 for c in manifest["clips"] if c.get("reasoning_steps"))
print(f"With reasoning steps: {with_reasoning}/{len(manifest['clips'])}")

durations = [c["duration_sec"] for c in manifest["clips"] if c.get("duration_sec")]
print(f"Duration range: {min(durations):.1f}-{max(durations):.1f}s")
PYEOF
```

**Expected**:
- Total clips: 20
- By task_type: 10 browser / 10 desktop (or close)
- With local video file: 20
- With reasoning steps: 20 (or close — depends on dataset quality)
- Duration range: ≤60s on all clips

## Step 7: Commit the manifest to the repo

```bash
cd /workspace/molmo-video-analyzer-kt
git add raw/datasets/psai-first-pass/manifest.json
git commit -m "study: freeze psai first-pass manifest (20 clips)"
```

**Note**: only the `manifest.json` gets committed, NOT the 20 MP4 files (they'd blow up the repo size). The `.gitignore` already excludes `raw/datasets/*/videos/` and `raw/assets/*.mp4`.

## Checklist before moving to the next runbook

- [ ] `manifest.json` exists at `raw/datasets/psai-first-pass/manifest.json`
- [ ] 20 clips selected, balanced browser/desktop
- [ ] All clips have `local_path` set and files exist on disk
- [ ] All clips have `duration_sec` set and ≤60
- [ ] Reasoning steps (or equivalent ground truth) is captured per clip
- [ ] Manifest committed to git

**All boxes ticked?** → `04-vllm-serving.md`

## Troubleshooting

- **`load_dataset` streams forever without finding enough candidates**: the filter is too strict. Loosen: drop `require_dom_for_browser`, widen difficulty to include Hard, drop dedupe.
- **`hf_hub_download` fails with 404**: the `video_path_hf` field holds a URL not a relative path. Change Step 3 to use `requests.get`.
- **ffprobe missing**: `apt-get install -y ffmpeg` (provides both ffmpeg and ffprobe).
- **All clips are >60s**: psai may lean toward longer tasks than we assumed. Options: trim all to 60s, re-sample with duration filter, or accept some trimmed clips.
- **Zero clips have reasoning_steps**: the field name is wrong. Inspect a row with `json.dumps(row, indent=2, default=str)` to find the right field.

## Discoveries log

- (empty — first execution pending)
