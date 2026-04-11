"""
Gemini harness — bypasses LiteLLM and uses google-genai directly because
LiteLLM's Vertex AI video adapter silently drops `video_url` content (confirmed
2026-04-10: LiteLLM returned prompt_tokens=17 with no video processed).

Sends each chunk as `inline_data` (base64 video bytes embedded in the request).

Usage (first-pass apples-to-apples):
    python3 run_gemini_harness.py --model gemini-2.5-flash --out gemini-2.5-flash.parquet --thinking-budget 0
    python3 run_gemini_harness.py --model gemini-2.5-pro --out gemini-2.5-pro.parquet --thinking-budget -1 --max-tokens 3000

Usage (capability-ceiling pass 2 — higher media resolution + optional full-video manifest):
    python3 run_gemini_harness.py --model gemini-2.5-flash \
        --out gemini-2.5-flash-ceiling.parquet \
        --media-resolution HIGH \
        --manifest raw/datasets/psai-first-pass/manifest-ceiling.json \
        --out-dir raw/model-outputs/ceiling-pass \
        --prompt-file wiki/prompts/gemini-structured-schema.md \
        --thinking-budget 0 --max-tokens 3000
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types

DEFAULT_MANIFEST = Path("/workspace/molmo-video-analyzer-kt/raw/datasets/psai-first-pass/manifest.json")
DEFAULT_OUTPUT_DIR = Path("/workspace/molmo-video-analyzer-kt/raw/model-outputs/first-pass")

DEFAULT_PROMPT = """You are analyzing a screen recording of a user performing a computer task.

Describe what happens in this video in detail. Include:

1. **Application and environment**: which app(s) are visible, what OS, any notable UI chrome
2. **Text visible on screen**: exact text from titles, headings, labels, buttons, visible content
3. **User actions in order**: every click, keystroke, scroll, drag, menu open, tab switch — cite approximate timestamps in seconds
4. **UI state changes**: what changes after each action
5. **Apparent overall goal**: what task is the user trying to accomplish

Be precise and grounded in what you actually see. Do not speculate beyond the visual evidence. If text is too small to read, say so explicitly rather than guessing."""


# Valid media_resolution values (Vertex AI).
# LOW = 64 tok/frame, DEFAULT/MEDIUM = 70 tok/frame, HIGH = 280 tok/frame.
MEDIA_RESOLUTION_MAP = {
    "LOW": "MEDIA_RESOLUTION_LOW",
    "MEDIUM": "MEDIA_RESOLUTION_MEDIUM",
    "HIGH": "MEDIA_RESOLUTION_HIGH",
    "DEFAULT": None,   # omit from config, use server default
}


def load_prompt(prompt_file: str | None) -> str:
    """Load a prompt from a file, stripping YAML frontmatter if present."""
    if not prompt_file:
        return DEFAULT_PROMPT
    text = Path(prompt_file).read_text()
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            text = text[end + 5:]
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. gemini-2.5-flash, gemini-2.5-pro, gemini-3-pro-preview")
    ap.add_argument("--out", required=True, help="Output parquet filename (relative to --out-dir)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory (default: first-pass dir)")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to manifest.json (default: first-pass manifest)")
    ap.add_argument("--prompt-file", default=None, help="Path to a prompt file (markdown, frontmatter-stripped). Default: built-in first-pass prompt.")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking-budget", type=int, default=0, help="0 disables reasoning tokens (Gemini 2.5 Flash); -1 for dynamic thinking (required for Gemini 2.5 Pro); positive int = fixed budget")
    ap.add_argument("--media-resolution", default="DEFAULT", choices=list(MEDIA_RESOLUTION_MAP.keys()),
                    help="Vertex AI media_resolution. HIGH = 280 tok/frame (4x default), recommended for capability-ceiling pass. Default: server default (~70 tok/frame).")
    ap.add_argument("--limit", type=int, default=0, help="Only process N chunks (0 = all)")
    args = ap.parse_args()

    PROMPT = load_prompt(args.prompt_file)
    if args.prompt_file:
        print("Prompt:  " + args.prompt_file + " (" + str(len(PROMPT)) + " chars)")
    else:
        print("Prompt:  built-in default (" + str(len(PROMPT)) + " chars)")

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / args.out

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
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
    media_res_value = MEDIA_RESOLUTION_MAP[args.media_resolution]
    print("Media:   " + (media_res_value or "server default (~70 tok/frame)"))
    print()

    client = genai.Client()
    cfg_kwargs = {
        "temperature": args.temperature,
        "max_output_tokens": args.max_tokens,
    }
    if args.thinking_budget is not None:
        # 0 = disabled (Flash only), -1 = dynamic (Pro), positive = fixed budget
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=args.thinking_budget)
    if media_res_value is not None:
        # Vertex AI media_resolution is set at the config level in google-genai 1.x
        cfg_kwargs["media_resolution"] = media_res_value
    cfg = types.GenerateContentConfig(**cfg_kwargs)

    rows = []
    t_total_start = time.time()

    for i, (task, chunk) in enumerate(jobs):
        chunk_abs = (manifest_path.parent / chunk["chunk_path"]).resolve()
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
