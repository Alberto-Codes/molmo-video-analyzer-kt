"""Run olmOCR on extracted keyframes via vLLM OpenAI-compat API.

Processes every .jpg in keyframes/<uid>/ directories, saves per-frame
OCR text to ocr_text/<uid>.json. Designed for sequential processing
on a single GPU (no batching needed at 216 frames).

Usage:
  python scripts/run_olmocr_keyframes.py \
    --keyframes-dir raw/datasets/psai-fresh-test/keyframes \
    --out-dir raw/datasets/psai-fresh-test/ocr_text \
    --api-base http://127.0.0.1:8100/v1
"""
from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import httpx

# olmOCR prompt template (from olmocr.prompts.build_finetuning_prompt)
OLMOCR_PROMPT = (
    "Below is the image of one page of a document, as well as some raw textual "
    "content that was previously extracted for it. Just return the plain text "
    "representation of this document as if you were reading it naturally.\n"
    "Do not hallucinate.\n"
    "RAW_TEXT_START\n\nRAW_TEXT_END"
)

# Override: for screenshots (not documents), we want a slightly different prompt
SCREEN_OCR_PROMPT = (
    "Below is a screenshot of a computer screen. Read ALL visible text on the "
    "screen and return it exactly as written. Include:\n"
    "- Window titles and title bars\n"
    "- Browser address bar URLs\n"
    "- Button labels and menu items\n"
    "- Any body text, headings, or content visible\n"
    "- Taskbar items and system tray text\n"
    "- Tab names in browsers\n\n"
    "Return the text organized by screen region (top to bottom, left to right). "
    "If text is too small to read clearly, write [unclear]. Do not guess or "
    "hallucinate text that isn't visible."
)


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def ocr_frame(client: httpx.Client, api_base: str, image_path: Path, model: str) -> str:
    b64 = encode_image(image_path)
    resp = client.post(
        f"{api_base}/chat/completions",
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": SCREEN_OCR_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
            "max_tokens": 2000,
            "temperature": 0.0,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframes-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--model", default="allenai/olmOCR-2-7B-1025-FP8")
    args = parser.parse_args()

    kf_dir = Path(args.keyframes_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    uid_dirs = sorted([d for d in kf_dir.iterdir() if d.is_dir()])
    print(f"Processing {len(uid_dirs)} clips")

    client = httpx.Client()
    total_frames = 0
    total_time = 0.0

    for uid_dir in uid_dirs:
        uid = uid_dir.name
        frames = sorted(uid_dir.glob("*.jpg"))
        if not frames:
            print(f"  [{uid}] no frames, skipping")
            continue

        # Sample every 5th frame (1 per 5s instead of 1 per 1s) to keep it fast
        # For 60s clips this gives ~12 frames — enough to capture all visible text
        sampled = frames[::5]
        if frames[-1] not in sampled:
            sampled.append(frames[-1])

        print(f"  [{uid}] {len(sampled)} frames (sampled from {len(frames)})")

        frame_texts = []
        for frame_path in sampled:
            t0 = time.time()
            try:
                text = ocr_frame(client, args.api_base, frame_path, args.model)
                elapsed = time.time() - t0
                frame_texts.append({
                    "frame": frame_path.name,
                    "text": text,
                    "time_sec": round(elapsed, 2),
                })
                total_frames += 1
                total_time += elapsed
            except Exception as e:
                print(f"    ERROR on {frame_path.name}: {str(e)[:80]}")
                frame_texts.append({
                    "frame": frame_path.name,
                    "text": "",
                    "error": str(e)[:200],
                })

        # Save per-clip OCR results
        out_file = out_dir / f"{uid}.json"
        out_file.write_text(json.dumps({
            "uid": uid,
            "total_frames": len(frames),
            "sampled_frames": len(sampled),
            "frame_texts": frame_texts,
        }, indent=2))
        print(f"    → {out_file.name} ({len(frame_texts)} frames)")

    print(f"\nDone: {total_frames} frames in {total_time:.0f}s ({total_time/max(total_frames,1):.1f}s/frame)")


if __name__ == "__main__":
    main()
