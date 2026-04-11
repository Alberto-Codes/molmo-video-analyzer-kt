"""
Primary judge: Gemini 2.5 Pro scores each (task, chunk, model) VLM output.

Rubric (1-5 integer per axis + one-sentence rationale):
  1. application_recognition: Are the visible apps correctly named?
  2. text_reading:           Is on-screen text read accurately?
  3. action_accuracy:        Do described actions match the events log?
  4. task_understanding:     Does stated goal match task_name?
  5. hallucination_absence:  How grounded is the description? (5 = no invention)

Plus:
  - overall (1-5 int, rounded mean of axes)
  - key_failure (one sentence)

Methodology (per study page + arXiv:2506.13639):
  - 3 samples per judgment at temperature 0.7, mean-aggregated
  - Dynamic thinking enabled (required for Gemini 2.5 Pro)
  - Structured JSON output via response_schema

Concurrency: ThreadPoolExecutor, default 8 workers.
Expected wall time: ~10-20 min for 240 rows × 3 samples = 720 calls.

Usage:
    python3 scripts/run_judge.py \
        --inputs-glob 'raw/model-outputs/first-pass/*-full.parquet' \
        --out raw/model-outputs/first-pass/judge-scores-gemini25pro.parquet \
        --workers 8
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types

JUDGE_MODEL = "gemini-2.5-pro"
TEMPERATURE = 0.7
N_SAMPLES = 3
MAX_OUTPUT_TOKENS = 5000  # Gemini 2.5 Pro thinking burns a lot; need headroom so rationale JSON isn't truncated
RETRY_429_ATTEMPTS = 4
RETRY_429_BASE_DELAY = 8.0
REQUEST_TIMEOUT_SEC = 180.0  # per-call hard timeout — prevents hung sockets from blocking the whole run

# Events to keep in the ground-truth summary. We skip `move` (mouse movement spam)
# and keep everything actionable: clicks, keystrokes, scrolling, app focus changes.
SIGNIFICANT_EVENTS = {"click", "double_click", "right_click", "scroll", "key", "key_press", "window_focus"}

# Response schema for structured JSON output (raw JSON Schema dict, NOT Pydantic).
# Gemini's `response_schema` only supports a constrained subset of JSON Schema.
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "application_recognition": {"type": "integer", "minimum": 1, "maximum": 5},
        "application_recognition_reasoning": {"type": "string"},
        "text_reading": {"type": "integer", "minimum": 1, "maximum": 5},
        "text_reading_reasoning": {"type": "string"},
        "action_accuracy": {"type": "integer", "minimum": 1, "maximum": 5},
        "action_accuracy_reasoning": {"type": "string"},
        "task_understanding": {"type": "integer", "minimum": 1, "maximum": 5},
        "task_understanding_reasoning": {"type": "string"},
        "hallucination_absence": {"type": "integer", "minimum": 1, "maximum": 5},
        "hallucination_reasoning": {"type": "string"},
        "overall": {"type": "integer", "minimum": 1, "maximum": 5},
        "key_failure": {"type": "string"},
    },
    "required": [
        "application_recognition", "application_recognition_reasoning",
        "text_reading", "text_reading_reasoning",
        "action_accuracy", "action_accuracy_reasoning",
        "task_understanding", "task_understanding_reasoning",
        "hallucination_absence", "hallucination_reasoning",
        "overall", "key_failure",
    ],
}

AXES = [
    "application_recognition",
    "text_reading",
    "action_accuracy",
    "task_understanding",
    "hallucination_absence",
    "overall",
]


def slice_events_to_chunk(task, chunk):
    """Return (events_in_window, t0_rel) where events are filtered to the chunk
    time window and normalized so the first event starts at 0."""
    events_raw = task.get("events")
    events = json.loads(events_raw) if isinstance(events_raw, str) else (events_raw or [])
    t0 = task.get("events_t0", 0.0)
    win_lo = t0 + chunk["start_sec"]
    win_hi = t0 + chunk["end_sec"]
    filtered = []
    for e in events:
        ts = e.get("time_stamp")
        if ts is None:
            continue
        if ts < win_lo or ts >= win_hi:
            continue
        action = e.get("action", "")
        if action not in SIGNIFICANT_EVENTS:
            continue
        e_rel = dict(e)
        e_rel["time_stamp"] = round(ts - win_lo, 2)
        filtered.append(e_rel)
    return filtered


def format_events_summary(events, max_events=80):
    """Compact one-line-per-event summary for the judge prompt."""
    if not events:
        return "(no significant click/key/scroll events in this time window)"
    lines = []
    for e in events[:max_events]:
        t = e["time_stamp"]
        action = e.get("action", "?")
        parts = [f"{t:6.2f}s", action]
        if e.get("x") is not None and e.get("y") is not None:
            parts.append(f"({int(e['x'])},{int(e['y'])})")
        if e.get("button"):
            parts.append(f"btn={e['button']}")
        if e.get("key"):
            parts.append(f"key={e['key']}")
        if e.get("app_name"):
            parts.append(f"app={e['app_name']}")
        if e.get("window_title"):
            wt = e["window_title"]
            if len(wt) > 60:
                wt = wt[:57] + "..."
            parts.append(f'win="{wt}"')
        lines.append(" ".join(parts))
    suffix = ""
    if len(events) > max_events:
        suffix = f"\n... [{len(events) - max_events} more significant events truncated]"
    return "\n".join(lines) + suffix


def build_judge_prompt(task, chunk, model_name, model_output, events_in_window):
    events_str = format_events_summary(events_in_window)
    reasoning_steps = task.get("reasoning_steps") or []
    reasoning_str = ""
    if reasoning_steps:
        reasoning_str = "\n".join(f"- {s}" for s in reasoning_steps)
    else:
        reasoning_str = "(none provided in the dataset for this task)"

    return f"""You are an expert evaluator scoring a vision-language model's description of a screen recording chunk.

# The video clip
**Task given to the user:** {task['task_name']}
**Category:** {task['category']}
**Chunk time range (within the full recording):** {chunk['start_sec']:.1f}s – {chunk['end_sec']:.1f}s

# Ground truth events in this time window
(Filtered to significant events: clicks, scrolls, keypresses, window focus changes. Timestamps normalized to start at 0s within the chunk.)

{events_str}

# Reference reasoning steps (if available from dataset authors)
{reasoning_str}

# Model being evaluated
**Model:** {model_name}

# Model's description of the video
{model_output}

# Your scoring task
Score the model's description on these 5 axes (integer 1-5 each) and give a one-sentence rationale per axis:

1. **application_recognition** — Are the visible app(s) correctly identified by name? 5 = all apps correctly named, 3 = partly correct or generic, 1 = wrong app entirely.
2. **text_reading** — Is on-screen text (titles, headings, labels, content) read accurately? 5 = quoted text matches what's actually on screen, 1 = text is wrong or fabricated.
3. **action_accuracy** — Do the described user actions match the ground truth events (action types, order, approximate timing)? 5 = described actions align well with the events log, 1 = actions don't match at all.
4. **task_understanding** — Does the model's stated overall goal align with the task the user was given? 5 = matches the task_name, 1 = misses the goal entirely.
5. **hallucination_absence** — How grounded is the description in what's actually visible? 5 = no inventions or unwarranted claims, 1 = heavy hallucination.

Also provide:
- **overall** (integer 1-5, rounded mean of the 5 axes)
- **key_failure** — one short sentence describing the single biggest issue (or "none" if the description is strong)

Respond with JSON matching the schema."""


def call_judge(client, prompt):
    """Single judge call. Returns dict with scores or raises.
    Retries on 429 RESOURCE_EXHAUSTED with exponential backoff.
    Hard per-call timeout via google-genai http_options."""
    cfg = types.GenerateContentConfig(
        temperature=TEMPERATURE,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking_config=types.ThinkingConfig(thinking_budget=-1),
        response_mime_type="application/json",
        response_schema=JUDGE_SCHEMA,
        http_options=types.HttpOptions(timeout=int(REQUEST_TIMEOUT_SEC * 1000)),  # milliseconds
    )
    last_err = None
    for attempt in range(RETRY_429_ATTEMPTS):
        try:
            resp = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=[types.Part(text=prompt)],
                config=cfg,
            )
            text = resp.text or ""
            return json.loads(text), resp.usage_metadata
        except Exception as e:
            last_err = e
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                delay = RETRY_429_BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue
            # Non-429 (e.g. JSONDecodeError from truncation, timeouts) — don't retry, bubble up
            raise
    raise last_err


def score_row(row_idx, row, task, chunk, events_in_window, n_samples, client):
    """Run n_samples judge calls for one row, return list of sample dicts + usage."""
    model_output = row["output"] or "(empty output)"
    prompt = build_judge_prompt(task, chunk, row["model"], model_output, events_in_window)

    samples = []
    errors = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for i in range(n_samples):
        try:
            scores, usage = call_judge(client, prompt)
            samples.append(scores)
            total_prompt_tokens += usage.prompt_token_count or 0
            total_completion_tokens += (usage.candidates_token_count or 0)
        except Exception as e:
            errors.append(f"sample {i}: {type(e).__name__}: {str(e)[:200]}")

    return {
        "row_idx": row_idx,
        "samples": samples,
        "errors": errors,
        "judge_prompt_tokens": total_prompt_tokens,
        "judge_completion_tokens": total_completion_tokens,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-glob", required=True, help="Glob for input parquet files (per-model)")
    ap.add_argument("--manifest", default="raw/datasets/psai-first-pass/manifest.json")
    ap.add_argument("--out", required=True, help="Output judge-scores parquet path")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows")
    ap.add_argument("--resume-from", default=None, help="Path to existing judge parquet; only re-judge rows with n_samples < 3")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    tasks_by_id = {t["id"]: t for t in manifest["tasks"]}

    input_files = sorted(glob.glob(args.inputs_glob))
    if not input_files:
        sys.exit(f"No files matched --inputs-glob {args.inputs_glob}")
    print(f"Input files ({len(input_files)}):")
    for f in input_files:
        print(f"  {f}")
    print()

    dfs = []
    for f in input_files:
        df = pd.read_parquet(f)
        print(f"  {Path(f).name}: {len(df)} rows")
        dfs.append(df)
    all_rows = pd.concat(dfs, ignore_index=True)
    if args.limit > 0:
        all_rows = all_rows.head(args.limit)

    resume_df = None
    resume_rows_skipped = 0
    if args.resume_from and Path(args.resume_from).exists():
        resume_df = pd.read_parquet(args.resume_from)
        # Skip rows already fully scored in the existing parquet
        fully_scored_keys = set(
            tuple(k) for k in resume_df[resume_df["n_samples"] == N_SAMPLES][["task_id", "chunk_idx", "model"]].to_records(index=False)
        )
        mask = [
            (r["task_id"], r["chunk_idx"], r["model"]) not in fully_scored_keys
            for _, r in all_rows.iterrows()
        ]
        resume_rows_skipped = (~pd.Series(mask)).sum()
        all_rows = all_rows[mask].reset_index(drop=True)
        print(f"Resume: skipping {resume_rows_skipped} already-scored rows from {args.resume_from}")

    print(f"Total rows to judge: {len(all_rows)}")
    print()

    # Pre-slice events for each row so we don't re-parse per sample
    print("Pre-slicing events per row...")
    per_row = []
    for idx, row in all_rows.iterrows():
        task = tasks_by_id[row["task_id"]]
        chunk = next(c for c in task["chunks"] if c["chunk_idx"] == row["chunk_idx"])
        events_in_window = slice_events_to_chunk(task, chunk)
        per_row.append((idx, row, task, chunk, events_in_window))
    print(f"  Done. {sum(len(ev) for _, _, _, _, ev in per_row)} significant events across {len(per_row)} rows")
    print()

    client = genai.Client()

    print(f"Judging {len(per_row)} rows × {N_SAMPLES} samples each with {args.workers} workers...")
    t_start = time.time()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def build_row_dict(idx, res):
        """Convert an in-progress result into the final row dict shape used at save time."""
        _, row, _, _, events_in_window = per_row[idx]
        samples = (res or {}).get("samples") or []
        base = {
            "task_id": row["task_id"],
            "category": row["category"],
            "difficulty": row["difficulty"],
            "chunk_idx": row["chunk_idx"],
            "chunk_path": row["chunk_path"],
            "start_sec": row["start_sec"],
            "end_sec": row["end_sec"],
            "events_in_window": len(events_in_window),
            "model": row["model"],
            "model_output_tokens": row["completion_tokens"],
            "n_samples": len(samples),
            "judge_prompt_tokens": (res or {}).get("judge_prompt_tokens", 0),
            "judge_completion_tokens": (res or {}).get("judge_completion_tokens", 0),
            "judge_errors": "; ".join((res or {}).get("errors") or []) or None,
        }
        for axis in AXES:
            vals = [s.get(axis) for s in samples if isinstance(s.get(axis), (int, float))]
            base[f"{axis}_mean"] = round(sum(vals) / len(vals), 3) if vals else None
            base[f"{axis}_std"] = round((sum((v - base[f"{axis}_mean"]) ** 2 for v in vals) / len(vals)) ** 0.5, 3) if len(vals) >= 2 else None
        if samples:
            s0 = samples[0]
            base["application_recognition_reasoning"] = s0.get("application_recognition_reasoning")
            base["text_reading_reasoning"] = s0.get("text_reading_reasoning")
            base["action_accuracy_reasoning"] = s0.get("action_accuracy_reasoning")
            base["task_understanding_reasoning"] = s0.get("task_understanding_reasoning")
            base["hallucination_reasoning"] = s0.get("hallucination_reasoning")
            base["key_failure"] = s0.get("key_failure")
        return base

    def save_incremental(results):
        """Write the current results list to the output parquet. Called after each completed row."""
        rows = [build_row_dict(i, r) for i, r in enumerate(results) if r is not None]
        if rows:
            pd.DataFrame(rows).to_parquet(out_path, index=False)

    results = [None] * len(per_row)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(score_row, i, r, t, c, ev, N_SAMPLES, client): i
            for i, (_, r, t, c, ev) in enumerate(per_row)
        }
        done = 0
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                res = fut.result()
                results[i] = res
            except Exception as e:
                results[i] = {
                    "row_idx": i,
                    "samples": [],
                    "errors": [f"outer: {type(e).__name__}: {str(e)[:200]}"],
                    "judge_prompt_tokens": 0,
                    "judge_completion_tokens": 0,
                }
            done += 1
            row = per_row[i][1]
            n_ok = len(results[i]["samples"])
            elapsed = time.time() - t_start
            rate = done / elapsed if elapsed > 0 else 0
            eta = (len(per_row) - done) / rate if rate > 0 else 0
            print(
                f"[{done:3d}/{len(per_row)}] task {row['task_id']:2d} chunk {row['chunk_idx']} "
                f"{row['model']:42s} samples_ok={n_ok}/{N_SAMPLES}  elapsed={elapsed:6.0f}s  eta={eta:5.0f}s",
                flush=True,
            )
            # Incremental save: rewrite the full parquet after each row.
            # Prevents losing everything to a single hung request at the tail.
            save_incremental(results)

    print()
    print(f"Judging complete in {time.time() - t_start:.1f}s")
    print()

    # Build final output dataframe — reuse build_row_dict for consistency with incremental saves.
    out_rows = [build_row_dict(i, results[i]) for i in range(len(per_row))]
    out_df = pd.DataFrame(out_rows)

    # If resume mode: merge with the existing parquet, preferring fresh rows
    if resume_df is not None and resume_rows_skipped > 0:
        # Keep only the fully-scored rows from the old parquet
        kept = resume_df[resume_df["n_samples"] == N_SAMPLES].copy()
        combined = pd.concat([kept, out_df], ignore_index=True)
        # Dedupe by (task_id, chunk_idx, model), keeping the last (newly judged) one
        combined = combined.drop_duplicates(subset=["task_id", "chunk_idx", "model"], keep="last").reset_index(drop=True)
        out_df = combined
        print(f"Merged with {len(kept)} previously-scored rows; final row count {len(out_df)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    # Summary
    n_scored = int(out_df["n_samples"].apply(lambda n: n == N_SAMPLES).sum())
    n_partial = int(out_df["n_samples"].apply(lambda n: 0 < n < N_SAMPLES).sum())
    n_failed = int(out_df["n_samples"].apply(lambda n: n == 0).sum())

    print(f"Saved: {out_path}")
    print(f"Rows: {len(out_df)}  fully scored: {n_scored}  partial: {n_partial}  failed: {n_failed}")
    print()
    print("Mean overall score by model:")
    pivot = out_df.groupby("model")["overall_mean"].mean().sort_values(ascending=False)
    for model, score in pivot.items():
        print(f"  {model:50s} {score:.3f}")
    print()
    print("Mean per-axis score by model:")
    axis_means = (
        out_df.groupby("model")[[f"{a}_mean" for a in AXES]].mean().round(3)
    )
    print(axis_means.to_string())


if __name__ == "__main__":
    main()
