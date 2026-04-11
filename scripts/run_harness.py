"""
Runs inference on all (task, chunk) pairs for a single model.
Writes raw-responses.parquet incrementally (one row appended per call).

Usage:
    python3 run_harness.py \
        --model hosted_vllm/allenai/Molmo2-8B \
        --api-base http://127.0.0.1:8000/v1 \
        --out molmo2-8b.parquet
"""
import argparse
import json
import time
from pathlib import Path

import litellm
import pandas as pd

litellm.set_verbose = False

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
    ap.add_argument("--model", required=True, help="LiteLLM model string")
    ap.add_argument("--api-base", required=True, help="vLLM server URL")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--out", required=True, help="Output parquet filename (relative to OUTPUT_DIR)")
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.0)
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

    rows = []
    t_total_start = time.time()

    for i, (task, chunk) in enumerate(jobs):
        chunk_abs = (MANIFEST_PATH.parent / chunk["chunk_path"]).resolve()
        file_url = "file://" + str(chunk_abs)

        t0 = time.time()
        err = None
        content = None
        prompt_tokens = None
        completion_tokens = None

        try:
            resp = litellm.completion(
                model=args.model,
                api_base=args.api_base,
                api_key=args.api_key,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": file_url}},
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ],
            )
            content = resp.choices[0].message.content
            prompt_tokens = resp.usage.prompt_tokens
            completion_tokens = resp.usage.completion_tokens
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
                "model": args.model,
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
