"""
Gemini harness — bypasses LiteLLM and uses google-genai directly because
LiteLLM's Vertex AI video adapter silently drops `video_url` content (confirmed
2026-04-10: LiteLLM returned prompt_tokens=17 with no video processed).

Sends each chunk as `inline_data` (base64 video bytes embedded in the request).

Usage:
    python3 run_gemini_harness.py --model gemini-2.5-flash --out gemini-2.5-flash.parquet
    python3 run_gemini_harness.py --model gemini-3-pro-preview --out gemini-3.1-pro.parquet
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types

MANIFEST_PATH = Path("/workspace/molmo-video-analyzer-kt/raw/datasets/psai-first-pass/manifest.json")
OUTPUT_DIR = Path("/workspace/molmo-video-analyzer-kt/raw/model-outputs/first-pass")

PROMPT = """You are analyzing a screen recording of a user performing a computer task.

Describe what happens in this video in detail. Include:

1. **Application and environment**: which app(s) are visible, what OS, any notable UI chrome
2. **Text visible on screen**: exact text from titles, headings, labels, buttons, visible content
3. **User actions in order**: every click, keystroke, scroll, drag, menu open, tab switch — cite approximate timestamps in seconds
4. **UI state changes**: what changes after each action
5. **Apparent overall goal**: what task is the user trying to accomplish

Be precise and grounded in what you actually see. Do not speculate beyond the visual evidence. If text is too small to read, say so explicitly rather than guessing."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. gemini-2.5-flash, gemini-2.5-pro, gemini-3-pro-preview")
    ap.add_argument("--out", required=True, help="Output parquet filename (relative to OUTPUT_DIR)")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking-budget", type=int, default=0, help="0 disables reasoning tokens (Gemini 2.5 Flash); -1 for dynamic thinking (required for Gemini 2.5 Pro); positive int = fixed budget")
    ap.add_argument("--limit", type=int, default=0, help="Only process N chunks (0 = all)")
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / args.out

    manifest = json.loads(MANIFEST_PATH.read_text())
    tasks = manifest["tasks"]
    jobs = []
    for task in tasks:
        for chunk in task.get("chunks", []):
            jobs.append((task, chunk))
    if args.limit > 0:
        jobs = jobs[: args.limit]

    print("Model:   " + args.model)
    print("Jobs:    " + str(len(jobs)) + " chunks across " + str(len(tasks)) + " tasks")
    print("Output:  " + str(out_path))
    print()

    client = genai.Client()
    cfg_kwargs = {
        "temperature": args.temperature,
        "max_output_tokens": args.max_tokens,
    }
    if args.thinking_budget is not None:
        # 0 = disabled (Flash only), -1 = dynamic (Pro), positive = fixed budget
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=args.thinking_budget)
    cfg = types.GenerateContentConfig(**cfg_kwargs)

    rows = []
    t_total_start = time.time()

    for i, (task, chunk) in enumerate(jobs):
        chunk_abs = (MANIFEST_PATH.parent / chunk["chunk_path"]).resolve()
        video_bytes = chunk_abs.read_bytes()

        t0 = time.time()
        err = None
        content = None
        prompt_tokens = None
        completion_tokens = None

        try:
            resp = client.models.generate_content(
                model=args.model,
                contents=[
                    types.Part(inline_data=types.Blob(mime_type="video/mp4", data=video_bytes)),
                    types.Part(text=PROMPT),
                ],
                config=cfg,
            )
            content = resp.text
            um = resp.usage_metadata
            prompt_tokens = um.prompt_token_count
            completion_tokens = um.candidates_token_count
        except Exception as e:
            err = type(e).__name__ + ": " + str(e)[:400]

        elapsed = time.time() - t0

        rows.append(
            {
                "task_id": task["id"],
                "unique_data_id": task["unique_data_id"],
                "category": task["category"],
                "difficulty": task["difficulty"],
                "chunk_idx": chunk["chunk_idx"],
                "chunk_path": chunk["chunk_path"],
                "start_sec": chunk["start_sec"],
                "end_sec": chunk["end_sec"],
                "events_in_window": chunk["events_count_in_window"],
                "model": "vertex_ai/" + args.model,
                "output": content,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_s": round(elapsed, 2),
                "error": err,
            }
        )

        status = "OK " if err is None else "ERR"
        tid = task["id"]
        cidx = chunk["chunk_idx"]
        cat = task["category"]
        toks = str(prompt_tokens) + "p+" + str(completion_tokens) + "c" if err is None else "-"
        line = (
            "[" + str(i + 1).rjust(3) + "/" + str(len(jobs)) + "] "
            + status
            + " task " + str(tid).rjust(2)
            + " chunk " + str(cidx)
            + " (" + cat.ljust(13) + ")"
            + " " + str(round(elapsed, 1)).rjust(5) + "s"
            + " " + toks
        )
        print(line, flush=True)

        pd.DataFrame(rows).to_parquet(out_path, index=False)

    total = time.time() - t_total_start
    df = pd.DataFrame(rows)
    n_ok = int(df["error"].isna().sum())
    n_err = len(df) - n_ok
    total_tokens = int(df["completion_tokens"].fillna(0).sum()) if n_ok else 0
    print()
    print("DONE in " + str(round(total, 1)) + "s — " + str(n_ok) + " ok / " + str(n_err) + " err, " + str(total_tokens) + " completion tokens")
    print("Saved: " + str(out_path))


if __name__ == "__main__":
    main()
