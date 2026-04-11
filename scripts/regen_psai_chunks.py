"""
Regenerate psai video files + 60s chunks on a fresh pod from the frozen
manifest. Runs runbook 03 steps 3 + 5 non-interactively.

Given a committed manifest.json with 20 tasks and their video_file paths,
this script:
  1. Downloads each task's video_file from anaisleila/computer-use-data-psai
     into the same dir as the manifest (raw/datasets/psai-first-pass/videos/)
  2. Re-runs the ffmpeg 60s chunking from runbook 03 step 5 for each task,
     producing raw/datasets/psai-first-pass/chunks/<uid>_chunkNN.mp4
  3. Verifies the chunks exist and updates in-memory references
     (does NOT modify the committed manifest.json — local_path is a pod
     artifact)

Idempotent: safe to re-run. Re-downloads via hf_hub_download use the local
HF cache.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

CHUNK_SEC = 60
MANIFEST_PATH = Path("/workspace/molmo-video-analyzer-kt/raw/datasets/psai-first-pass/manifest.json")

manifest = json.loads(MANIFEST_PATH.read_text())
tasks = manifest["tasks"]
base_dir = MANIFEST_PATH.parent
(base_dir / "chunks").mkdir(parents=True, exist_ok=True)

print(f"Tasks: {len(tasks)}")
print(f"Output dir: {base_dir}")
print()

# Step 1 + 2: download + ffprobe
print("=== Downloading videos ===")
ok = 0
for task in tasks:
    cid = task["id"]
    video_file = task["video_file"]
    try:
        local = hf_hub_download(
            repo_id="anaisleila/computer-use-data-psai",
            filename=video_file,
            repo_type="dataset",
            local_dir=str(base_dir),
        )
        task["_local_full_path"] = local
        ok += 1
    except Exception as e:
        msg = str(e)[:150]
        print(f"[{cid}] DOWNLOAD FAILED: {type(e).__name__}: {msg}")
        task["_local_full_path"] = None

print(f"Downloaded: {ok}/{len(tasks)}")
print()

# Step 3: re-chunk from the frozen chunk definitions
print("=== Re-chunking via ffmpeg ===")
total_chunks = 0
for task in tasks:
    local = task.get("_local_full_path")
    if not local:
        continue
    for chunk in task.get("chunks", []):
        chunk_path = base_dir / chunk["chunk_path"]
        if chunk_path.exists() and chunk_path.stat().st_size > 10_000:
            total_chunks += 1
            continue
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", str(chunk["start_sec"]),
            "-i", local,
            "-t", str(chunk["end_sec"] - chunk["start_sec"]),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-an",
            str(chunk_path),
        ]
        try:
            subprocess.run(cmd, check=True)
            total_chunks += 1
        except subprocess.CalledProcessError as e:
            print(f"[task {task['id']} chunk {chunk['chunk_idx']}] FFMPEG FAILED: {e}")

print(f"Chunks ready: {total_chunks}")

# Step 4: sanity check
print()
print("=== Sanity check ===")
missing = []
for task in tasks:
    for chunk in task.get("chunks", []):
        chunk_path = base_dir / chunk["chunk_path"]
        if not chunk_path.exists() or chunk_path.stat().st_size < 10_000:
            missing.append((task["id"], chunk["chunk_idx"], chunk["chunk_path"]))

if missing:
    print(f"MISSING {len(missing)} chunks:")
    for m in missing[:10]:
        print(f"  task {m[0]} chunk {m[1]} -> {m[2]}")
    sys.exit(1)
else:
    print(f"OK: all {total_chunks} chunks present")
    print(f"Videos: {sum(1 for t in tasks if t.get('_local_full_path'))}/{len(tasks)}")
