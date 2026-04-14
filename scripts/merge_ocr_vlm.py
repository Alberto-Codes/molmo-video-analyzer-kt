"""Merge olmOCR text + VLM action descriptions via a local text LLM.

Takes per-frame OCR text and per-clip VLM descriptions, feeds both into
Ollama to produce a grounded step-by-step that combines action understanding
(from the VLM) with accurate text reading (from OCR).

Usage:
  python scripts/merge_ocr_vlm.py \
    --ocr-dir raw/datasets/psai-fresh-test/ocr_text \
    --vlm-outputs raw/datasets/psai-fresh-test/best_config_outputs.json \
    --manifest raw/datasets/psai-fresh-test/fresh_test_manifest.json \
    --out raw/datasets/psai-fresh-test/hybrid_outputs.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MERGE_MODEL = "llama3:8b"

MERGE_PROMPT_TEMPLATE = """You are merging two sources of information about a computer screen recording into a single accurate description.

SOURCE 1 — OCR TEXT (what text is visible on screen, read by an OCR engine):
{ocr_summary}

SOURCE 2 — VLM DESCRIPTION (what actions the user performed, described by a vision model):
{vlm_description}

TASK NAME (what the user was trying to do):
{task_name}

YOUR JOB: Write a final, accurate step-by-step description of what the user did. Rules:
1. Use the OCR text to identify the correct application names, website URLs, button labels, and any text the user typed or read. The OCR text is the ground truth for WHAT TEXT is on screen.
2. Use the VLM description to understand the SEQUENCE of actions (clicks, scrolls, typing). The VLM saw the actual video frames and knows what happened in what order.
3. Where the VLM and OCR DISAGREE on text (e.g., VLM says "urbandictionary.com" but OCR shows "wordhippo.com"), TRUST THE OCR.
4. Where the VLM describes an action that has no support in the OCR text (e.g., VLM says "user clicks Download Audio button" but OCR never shows any "Download Audio" text), DROP that action — it's likely hallucinated.
5. Maximum 12 steps. Start with a 1-2 sentence overview naming the application and the user's goal.
6. Do not add information from neither source. Only merge what's given.

Write the merged description now:"""


def summarize_ocr(ocr_data: dict) -> str:
    """Compress per-frame OCR into a deduplicated text summary."""
    seen_lines: set[str] = set()
    summary_parts: list[str] = []

    for ft in ocr_data.get("frame_texts", []):
        text = ft.get("text", "").strip()
        if not text:
            continue
        # Deduplicate: only add lines we haven't seen before
        for line in text.split("\n"):
            line = line.strip()
            if line and line not in seen_lines and len(line) > 3:
                seen_lines.add(line)
                summary_parts.append(line)

    # Cap at ~2000 chars to fit in the merge prompt
    result = "\n".join(summary_parts)
    if len(result) > 2000:
        result = result[:2000] + "\n... [truncated]"
    return result


def merge_one(ocr_summary: str, vlm_description: str, task_name: str) -> str:
    prompt = MERGE_PROMPT_TEMPLATE.format(
        ocr_summary=ocr_summary,
        vlm_description=vlm_description,
        task_name=task_name,
    )
    resp = httpx.post(
        OLLAMA_URL,
        json={
            "model": MERGE_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 1000},
        },
        timeout=300.0,
    )
    resp.raise_for_status()
    return resp.json()["response"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr-dir", required=True)
    parser.add_argument("--vlm-outputs", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ocr_dir = Path(args.ocr_dir)
    vlm_outputs = json.loads(Path(args.vlm_outputs).read_text())
    manifest = json.loads(Path(args.manifest).read_text())
    out_path = Path(args.out)

    results = []
    for item, vlm_out in zip(manifest, vlm_outputs):
        uid = item["uid"]
        task_name = item["task_name"]

        # Load OCR text
        ocr_file = ocr_dir / f"{uid}.json"
        if ocr_file.exists():
            ocr_data = json.loads(ocr_file.read_text())
            ocr_summary = summarize_ocr(ocr_data)
        else:
            ocr_summary = "(no OCR data available)"

        vlm_desc = vlm_out.get("output", "")

        print(f"\n[{item.get('category', '?')[:7]}] {uid}")
        print(f"  OCR: {len(ocr_summary)} chars")
        print(f"  VLM: {len(vlm_desc)} chars")

        merged = merge_one(ocr_summary, vlm_desc, task_name)

        results.append({
            "uid": uid,
            "task_name": task_name,
            "output": merged,
            "ocr_chars": len(ocr_summary),
            "vlm_chars": len(vlm_desc),
        })

        print(f"  Merged: {len(merged)} chars")
        print(f"  Preview: {merged[:150]}")

    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {len(results)} merged outputs to {out_path}")


if __name__ == "__main__":
    main()
