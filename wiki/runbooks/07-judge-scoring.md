---
title: "Judge scoring: primary + reliability subset"
type: runbook
tags: [runbook, judge, llm-as-judge, reliability, scoring]
created: 2026-04-10
updated: 2026-04-11
execution_log: [2026-04-10 first-pass-complete, 2026-04-11 ceiling-pass-complete]
sources: [llm-as-judge-research]
---

> **✅ PRIMARY JUDGE EXECUTED 2026-04-10 evening**. 239/240 rows fully scored (3 samples each). Actual script at `scripts/run_judge.py`. Key differences from the pre-written design below:
>
> 1. **Chunk-aware iteration**, not flat 100-row. Loads all 5 model parquets from `raw/model-outputs/first-pass/*-full.parquet`, concatenates to 240 rows, slices `events` per chunk time window using `events_t0 + start_sec/end_sec`, filters events to significant types only (drops mouse-move spam, keeps click/scroll/key/window_focus).
> 2. **`thinking_budget=-1` is mandatory for Gemini 2.5 Pro.** `thinking_budget=0` is rejected with `INVALID_ARGUMENT: The model does not support setting thinking_budget to 0`. Dynamic thinking is the only working configuration for Pro variants.
> 3. **`max_output_tokens=5000`, not 2500.** Initial run at 2500 hit JSON truncation on 125/240 rows — reasoning tokens ate the budget before the structured rationale finished, producing `JSONDecodeError: Unterminated string`. 5000 is safe for the 5-axis rubric with rationales.
> 4. **Exponential backoff on 429** `RESOURCE_EXHAUSTED`. Vertex AI Gemini 2.5 Pro rate-limits around 60 RPM at our workers=8 setting. Base delay 8s, 2× backoff, 4 attempts. Without retries, ~10% of calls failed on the first pass.
> 5. **`--resume-from` mode.** The script loads an existing judge parquet and only re-judges rows with `n_samples < 3`, merging newly-scored rows back into the same file. Essential for iterating on token budget / rate limit fixes without re-running the clean rows.
> 6. **Concurrency via `ThreadPoolExecutor`** with 6-8 workers. 240 rows × 3 samples at 8 workers = ~27 min wall time (vs ~2 hours sequential).
> 7. **5 axes, not the ARGUS + VideoGUI + GUI-World tree.** Simplified rubric: `application_recognition`, `text_reading`, `action_accuracy`, `task_understanding`, `hallucination_absence`, plus `overall` and `key_failure`. The original tree was too complex to implement under pod-cost pressure; rubric V2 should at least split `action_accuracy` into sub-axes and drop the saturated `application_recognition`.
> 8. **Response schema is raw JSON Schema dict**, not Pydantic. Gemini's `response_schema` only supports a constrained subset and Pydantic models don't serialize cleanly. The schema is inlined in `scripts/run_judge.py`.
>
> **Primary judge results** (task-level overall, mean of 3 samples, n=20 tasks):
>
> | Rank | Model | Overall |
> |---|---|---:|
> | 1 | Gemini 2.5 Pro | **4.524** |
> | 2 | Gemini 2.5 Flash | 4.145 |
> | 3 | Gemma 4-31B dense | 3.824 |
> | 4 | Gemma 4-26B A4B MoE | 3.671 |
> | 5 | **Molmo 2-8B** | **2.016** |
>
> Full findings in the [study page Results section](../studies/vlm-computer-use-comparison.md#results-first-pass--2026-04-10).
>
> **⚠️ Secondary judge NOT YET RUN.** Gemini 2.5 Pro is judging Gemini 2.5 Pro AND Gemini 2.5 Flash targets (96 of 240 rows). Self-preference bias is unquantified. Tier-1 (closed frontier) rankings are provisional until a GPT-4o or Claude secondary judge runs on the 96 Gemini-target chunks. Tier-2 (Gemma) and Tier-3 (Molmo 2) rankings are unlikely to be affected.
>
> The rest of this runbook is retained for reference but should be read alongside `scripts/run_judge.py`.

# Judge scoring

**Purpose**: score the 240 inference outputs from runbook 06 (48 chunks × 5 models) using Gemini 2.5 Pro as the primary judge, plus a secondary judge (GPT-4o or Claude 4) on a 20% subset for self-preference bias detection. Produces the final comparison table.

**Runs on**: laptop with Vertex AI ADC (`~/.config/gcloud/application_default_credentials.json`) + `google-genai` + `pandas` + `pyarrow` in a venv. ~$2-3 in Gemini API + ~$1 in secondary judge.

**Time (first-pass actual)**: 27 min initial pass (8 workers) + 24 min resume pass for the partial rows = ~51 min total. Secondary judge not yet run.

**Methodology**: follows the [LLM-as-judge concept page](../concepts/llm-as-judge.md). Key choices:
- **Temperature 0.7** (not 0) — sampling beats greedy per arXiv:2506.13639
- **3 samples per judgment**, mean aggregation — gives free test-retest variance
- **Reasoning-first rubric** in the judge prompt
- **Reference transcripts** derived from psai reasoning steps (biggest calibration lever)
- **Secondary judge** on 20% subset — non-negotiable because Gemini judges Gemini targets

## Prerequisites

- Runbook 06 (harness execution) complete — 5 `*-full.parquet` files in `raw/model-outputs/first-pass/` (48 rows each = 240 total)
- Runbook 03 (dataset sampling) manifest has `events` (primary ground truth, 100% populated) and `events_t0` for time-window slicing
- Vertex AI access working (runbook 01 with `gcloud auth application-default set-quota-project`)
- Laptop venv with `google-genai`, `pandas`, `pyarrow` (no litellm needed — the judge goes direct through google-genai)
- Optional: OpenAI API key or Anthropic API key for secondary judge

## The judge script — what actually runs

**`scripts/run_judge.py`** is the committed implementation. Read it directly — the script is the source of truth and the design below is prose commentary on what's in it.

Key design choices baked into the script:

### Ground truth — events, not reasoning_steps

Runbook 03's first execution discovered that `reasoning_steps` is only ~22% populated across the psai corpus. The judge uses **`events`** (100% populated, timestamp-aligned mouse + keyboard + window-focus log) as primary ground truth, **`task_name`** as secondary, and **`reasoning_steps`** as tertiary when present.

For each (task, chunk, model) row, the script:

1. Looks up the task in the manifest
2. Slices events to the chunk time window: `events_t0 + chunk.start_sec ≤ ts < events_t0 + chunk.end_sec`
3. Filters to significant events only: `click`, `double_click`, `right_click`, `scroll`, `key`, `key_press`, `window_focus`. Drops `move` (mouse position tracking spam — 95% of the raw event volume).
4. Normalizes timestamps so the first event in the window starts at 0s
5. Formats as a compact per-event line: `t_rel action (x,y) btn=? key=? app=? win="..."`
6. Caps at 80 events per window (truncation marker if more)

### Rubric — 5 axes (simpler than the original plan)

The [study methodology](../studies/vlm-computer-use-comparison.md) originally spec'd an ARGUS + VideoGUI + GUI-World tree of axes. First-pass descoped to a flat 5-axis rubric for pod-cost reasons:

1. **`application_recognition`** (1-5): Are the visible app(s) correctly identified by name?
2. **`text_reading`** (1-5): Is on-screen text read accurately?
3. **`action_accuracy`** (1-5): Do described actions match the ground-truth events log (type, order, approximate timing)?
4. **`task_understanding`** (1-5): Does the stated overall goal align with `task_name`?
5. **`hallucination_absence`** (1-5, inverted): 5 = no inventions; 1 = heavy fabrication

Plus:
- **`overall`** (1-5 integer, rounded mean of the 5 axes)
- **`key_failure`** (one-sentence summary of the single biggest issue or "none")

**Known rubric V2 TODO**: `application_recognition` saturated at 4.16-4.96 across all 5 models on the first pass — non-discriminating. Drop or split into finer sub-axes. `action_accuracy` conflates type + order + timing — split into 3 sub-axes.

### Judge model config — the operational findings

- **Model**: `gemini-2.5-pro` (not 2.5 Flash — Pro's reasoning helps on rationale quality)
- **Temperature**: 0.7 (not 0) — sampling beats greedy per [arXiv:2506.13639](https://arxiv.org/abs/2506.13639)
- **`thinking_budget=-1`** (dynamic thinking) — **required**. `thinking_budget=0` is rejected on Pro variants with `400 INVALID_ARGUMENT`.
- **`max_output_tokens=5000`** — **not 2500**. At 2500, thinking tokens ate the budget and the structured-JSON rationale truncated mid-string on ~50% of rows (`JSONDecodeError: Unterminated string`). 5000 is safe for the 5-axis rubric with rationales.
- **3 samples per (row, judge)** mean-aggregated — gives free test-retest variance
- **Response schema**: raw JSON Schema dict, not Pydantic. Gemini's `response_schema` only supports a constrained subset and Pydantic models don't always serialize cleanly. Schema is inlined in `run_judge.py` as `JUDGE_SCHEMA`.
- **429 retry**: exponential backoff on `RESOURCE_EXHAUSTED` — 4 attempts, base delay 8s, 2× backoff. Without retries ~10% of calls fail intermittently at 8 workers.

### Concurrency — ThreadPoolExecutor with resume

The first pass used 6-8 workers. 240 rows × 3 samples = 720 judge calls in ~27 minutes at 8 workers; ~2 hours sequential. The script supports `--workers N`.

**`--resume-from <existing.parquet>`** is essential. Loads an existing judge parquet and skips rows with `n_samples == 3`, only re-judging partial/failed rows and merging them back into the same file. First-pass actual: initial run scored 115/240 fully / 108 partial / 17 failed at `max_output_tokens=2500`, then the resume pass at 5000 tokens brought it to 239/240 fully / 1 partial / 0 failed.

<details>
<summary>Original pre-execution script sketch (STALE — kept for reference only, do NOT use — conflicts with scripts/run_judge.py)</summary>

```python
#!/usr/bin/env python
"""Judge scoring with primary (Gemini 2.5 Pro) and secondary (GPT-4o) judges."""
import argparse
import json
import random
import sys
from pathlib import Path

import litellm
import pandas as pd
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))


# ─────────────────────────────────────────────────────────────────────────────
# Judge output schema — forces the judge to return structured scores
# ─────────────────────────────────────────────────────────────────────────────


class AxisScore(BaseModel):
    score: int = Field(ge=1, le=5, description="Score 1-5 on this axis")
    rationale: str = Field(description="One sentence justification")


class JudgeScores(BaseModel):
    action_accuracy: AxisScore = Field(
        description="Does the output correctly identify the user's actions and their order?"
    )
    goal_understanding: AxisScore = Field(
        description="Does the output correctly infer what the user is trying to accomplish?"
    )
    ui_recognition: AxisScore = Field(
        description="Does the output correctly identify specific UI elements (app names, buttons, form fields)?"
    )
    temporal_grounding: AxisScore = Field(
        description="Does the output correctly sequence events in time?"
    )
    hallucination: AxisScore = Field(
        description="Does the output avoid claims not supported by the reference? (5 = no hallucinations; 1 = major)"
    )


JUDGE_SYSTEM = """You are evaluating how accurately a vision-language model described a screen recording. You will see the reference reasoning steps (ground truth from the dataset) and the model's description.

Your job is to score the model's description on a 1-5 scale across 5 axes. For each axis, provide a 1-sentence rationale BEFORE the score — this is important. Think about each axis carefully before assigning a number.

Score definitions:
- 1 = completely wrong / missing / fabricated
- 2 = mostly wrong with a few correct elements
- 3 = half right half wrong
- 4 = mostly correct with minor errors
- 5 = perfectly accurate

Ignore response length. Penalize confident incorrect claims more than cautious hedging. Score each axis independently — a low score on one axis should not drag down the others unless they're affected by the same failure.
"""

JUDGE_USER_TEMPLATE = """Clip ID: {clip_id}
Clip type: {clip_type}

REFERENCE (ground truth from dataset):
{reference}

MODEL OUTPUT (to be scored):
{model_output}

Score the model output on all 5 axes."""


def build_reference(clip: dict) -> str:
    """Build a reference transcript from the clip's reasoning steps."""
    reasoning = clip.get("reasoning_steps")
    if not reasoning:
        return "(no reference available)"
    if isinstance(reasoning, list):
        return "\n".join(f"{i+1}. {step}" for i, step in enumerate(reasoning))
    return str(reasoning)


def judge_one(row: dict, manifest_clips: dict, judge_model: str, num_samples: int = 3) -> list:
    """Run the judge num_samples times on one row. Returns list of score dicts."""
    clip = manifest_clips.get(row["clip_id"])
    if not clip:
        return [{"error": f"No clip {row['clip_id']} in manifest"}]

    user_msg = JUDGE_USER_TEMPLATE.format(
        clip_id=row["clip_id"],
        clip_type=row.get("clip_type", "unknown"),
        reference=build_reference(clip),
        model_output=row["response"] or "(no output)",
    )

    samples = []
    for sample_idx in range(num_samples):
        try:
            resp = litellm.completion(
                model=judge_model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.7,  # per arXiv:2506.13639 — sampling > greedy
                max_tokens=2048,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "judge_scores", "schema": JudgeScores.model_json_schema()},
                },
            )
            scores_json = resp.choices[0].message.content
            scores = JudgeScores.model_validate_json(scores_json)
            samples.append(
                {
                    "sample_idx": sample_idx,
                    "action_accuracy": scores.action_accuracy.score,
                    "action_accuracy_rationale": scores.action_accuracy.rationale,
                    "goal_understanding": scores.goal_understanding.score,
                    "goal_understanding_rationale": scores.goal_understanding.rationale,
                    "ui_recognition": scores.ui_recognition.score,
                    "ui_recognition_rationale": scores.ui_recognition.rationale,
                    "temporal_grounding": scores.temporal_grounding.score,
                    "temporal_grounding_rationale": scores.temporal_grounding.rationale,
                    "hallucination": scores.hallucination.score,
                    "hallucination_rationale": scores.hallucination.rationale,
                    "error": None,
                }
            )
        except Exception as e:
            samples.append({"sample_idx": sample_idx, "error": str(e)})
    return samples


def aggregate_samples(samples: list) -> dict:
    """Mean across the 3 samples per axis, plus std for reliability."""
    import statistics

    axes = ["action_accuracy", "goal_understanding", "ui_recognition", "temporal_grounding", "hallucination"]
    valid = [s for s in samples if s.get("error") is None]
    if not valid:
        return {f"{a}_mean": None for a in axes} | {f"{a}_std": None for a in axes}

    result = {}
    for axis in axes:
        values = [s[axis] for s in valid]
        result[f"{axis}_mean"] = statistics.mean(values)
        result[f"{axis}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
    result["overall_mean"] = statistics.mean([result[f"{a}_mean"] for a in axes])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="raw-responses.parquet from runbook 06")
    ap.add_argument("--output", required=True, help="judge-scores.parquet output")
    ap.add_argument("--manifest", required=True, help="dataset manifest.json")
    ap.add_argument("--primary-judge", default="vertex_ai/gemini-2.5-pro")
    ap.add_argument(
        "--secondary-judge", default=None,
        help="e.g. openai/gpt-4o. If set, runs on 20%% random subset for reliability.",
    )
    ap.add_argument("--reliability-fraction", type=float, default=0.20)
    ap.add_argument("--num-samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Load inputs
    raw_df = pd.read_parquet(args.input)
    manifest = json.loads(Path(args.manifest).read_text())
    manifest_clips = {c["id"]: c for c in manifest["clips"]}

    # Reliability subset (deterministic by seed)
    random.seed(args.seed)
    n_reliability = int(len(raw_df) * args.reliability_fraction)
    reliability_indices = set(random.sample(range(len(raw_df)), n_reliability))
    print(f"Reliability subset: {n_reliability} rows (indices {sorted(reliability_indices)[:10]}...)")

    # Run primary judge
    primary_rows = []
    for idx, row in raw_df.iterrows():
        print(f"[{idx+1:3d}/{len(raw_df):3d}] primary judge on {row['model']:20s} clip {row['clip_id']:2d} ...", end="", flush=True)
        samples = judge_one(row.to_dict(), manifest_clips, args.primary_judge, num_samples=args.num_samples)
        agg = aggregate_samples(samples)
        primary_rows.append(
            {
                "clip_id": row["clip_id"],
                "clip_type": row.get("clip_type"),
                "model": row["model"],
                "judge": "primary",
                "in_reliability_subset": idx in reliability_indices,
                **agg,
                "raw_samples": json.dumps(samples, default=str),
            }
        )
        status = "✓" if agg.get("overall_mean") is not None else "✗"
        print(f"  {status} overall_mean={agg.get('overall_mean')}")

    # Run secondary judge on reliability subset
    secondary_rows = []
    if args.secondary_judge:
        print(f"\nRunning secondary judge ({args.secondary_judge}) on {n_reliability} rows...")
        for idx in reliability_indices:
            row = raw_df.iloc[idx]
            print(f"[rel] secondary {row['model']:20s} clip {row['clip_id']:2d} ...", end="", flush=True)
            samples = judge_one(row.to_dict(), manifest_clips, args.secondary_judge, num_samples=1)
            agg = aggregate_samples(samples)
            secondary_rows.append(
                {
                    "clip_id": row["clip_id"],
                    "clip_type": row.get("clip_type"),
                    "model": row["model"],
                    "judge": "secondary",
                    "in_reliability_subset": True,
                    **agg,
                    "raw_samples": json.dumps(samples, default=str),
                }
            )
            status = "✓" if agg.get("overall_mean") is not None else "✗"
            print(f"  {status} overall_mean={agg.get('overall_mean')}")

    # Save
    out_df = pd.DataFrame(primary_rows + secondary_rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.output)
    print(f"\nSaved {len(out_df)} rows to {args.output}")

    # Quick summary
    print("\n=== Primary judge results: mean per model ===")
    primary_summary = (
        out_df[out_df["judge"] == "primary"]
        .groupby("model")["overall_mean"]
        .agg(["mean", "std", "count"])
    )
    print(primary_summary)

    if args.secondary_judge:
        print("\n=== Reliability: primary vs secondary per axis ===")
        rel = out_df[out_df["in_reliability_subset"]]
        for axis in ["action_accuracy_mean", "goal_understanding_mean", "ui_recognition_mean", "temporal_grounding_mean", "hallucination_mean"]:
            primary_scores = rel[rel["judge"] == "primary"].set_index(["clip_id", "model"])[axis]
            secondary_scores = rel[rel["judge"] == "secondary"].set_index(["clip_id", "model"])[axis]
            joined = primary_scores.to_frame("primary").join(secondary_scores.to_frame("secondary"))
            corr = joined.corr(method="spearman").loc["primary", "secondary"]
            mean_diff = (joined["primary"] - joined["secondary"]).mean()
            print(f"  {axis:30s} Spearman ρ = {corr:.3f}, mean diff = {mean_diff:+.2f}")


if __name__ == "__main__":
    main()
```

</details>

## Step 1: Run the primary judge

```bash
cd ~/Projects/molmo-video-analyzer-kt
source .venv-kt/bin/activate   # laptop venv with google-genai, pandas, pyarrow
export GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/gcloud/application_default_credentials.json
export GOOGLE_CLOUD_PROJECT=<GCP_PROJECT_ID>
export GOOGLE_CLOUD_LOCATION=us-central1
export GOOGLE_GENAI_USE_VERTEXAI=true

python3 scripts/run_judge.py \
    --inputs-glob 'raw/model-outputs/first-pass/*-full.parquet' \
    --out raw/model-outputs/first-pass/judge-scores-gemini25pro.parquet \
    --workers 6
```

**Expected**: 240 rows × 3 samples = 720 judge calls at 6-8 workers. Wall time ~27 min on the first try; if some rows come back partial/failed, resume:

```bash
# Same command with --resume-from pointing at the existing parquet
python3 scripts/run_judge.py \
    --inputs-glob 'raw/model-outputs/first-pass/*-full.parquet' \
    --out raw/model-outputs/first-pass/judge-scores-gemini25pro.parquet \
    --resume-from raw/model-outputs/first-pass/judge-scores-gemini25pro.parquet \
    --workers 6
```

The resume pass only re-judges rows with `n_samples < 3`, merging into the same parquet. First-pass actual: initial run scored 115 fully / 108 partial / 17 failed (at stale `max_output_tokens=2500` — raised to 5000 in the committed script); resume pass brought it to 239/240 fully scored / 1 partial / 0 failed.

**Cost estimate (first-pass actual)**: ~842 successful calls total (507 initial + 335 resume), ~3M judge prompt tokens + ~1M output tokens. Vertex AI Gemini 2.5 Pro @ $1.25/M input + $5/M output = ~$3.75 + ~$5 = **~$9 for primary judge**.

## Step 1b: Run the secondary judge (NOT YET DONE on first pass)

The first pass did **not** run a secondary judge. Tier-1 (Gemini Pro + Flash) rankings are provisional until a GPT-4o or Claude reliability check runs on the 96 Gemini-target chunks (48 Pro + 48 Flash).

**Minimum viable secondary judge**:
- Target: `openai/gpt-4o` or `anthropic/claude-opus-4-5` or `anthropic/claude-sonnet-4-5`
- Scope: all 96 chunks where `model ∈ {vertex_ai/gemini-2.5-pro, vertex_ai/gemini-2.5-flash}` (no need to re-judge the 3 open models — Gemini has no reason to favor Ai2 or Google's own Gemma when the target is not a Gemini SKU)
- 3 samples per row: 288 total calls
- Compare per-axis means: any Gemini-target axis where the secondary judge scores >0.3 points lower than Gemini Pro is evidence of self-preference

**Implementation**: `scripts/run_judge.py` is not currently wired for alternate judges. Quickest path: add an `--alt-judge` flag that swaps the Vertex AI `gemini-2.5-pro` call for a LiteLLM `openai/gpt-4o` or `anthropic/...` call, keeping the same prompt + schema (GPT-4o / Claude both support JSON schema response format). OR write a parallel `scripts/run_judge_secondary.py` that uses OpenAI / Anthropic SDKs directly.

Cost estimate: ~288 × ~5k tokens × GPT-4o pricing ≈ **~$3**.

## Step 2: Task-level aggregation + comparison pivot

The judge scores chunks. The statistical unit per the methodology is **tasks** (n=20). The aggregation step groups chunks by `(task_id, model)`, takes the mean, and pivots.

```bash
python3 << 'PYEOF'
import pandas as pd
from pathlib import Path

df = pd.read_parquet("raw/model-outputs/first-pass/judge-scores-gemini25pro.parquet")
AXES = ["application_recognition", "text_reading", "action_accuracy",
        "task_understanding", "hallucination_absence", "overall"]

short = {
    "hosted_vllm/allenai/Molmo2-8B": "Molmo 2-8B",
    "hosted_vllm/google/gemma-4-26B-A4B-it": "Gemma 4-26B A4B",
    "hosted_vllm/google/gemma-4-31B-it": "Gemma 4-31B",
    "vertex_ai/gemini-2.5-flash": "Gemini 2.5 Flash",
    "vertex_ai/gemini-2.5-pro": "Gemini 2.5 Pro",
}
df["model_short"] = df["model"].map(short)
clean = df[df["overall_mean"].notna()].copy()

# Chunk-level -> task-level (mean per task per model)
task_level = clean.groupby(
    ["task_id", "category", "model_short"], as_index=False
)[[f"{a}_mean" for a in AXES]].mean()
task_level = task_level.rename(columns={f"{a}_mean": a for a in AXES})

# Pivot: task × model with overall score
col_order = ["Gemini 2.5 Pro", "Gemini 2.5 Flash", "Gemma 4-31B", "Gemma 4-26B A4B", "Molmo 2-8B"]
pivot = task_level.pivot_table(values="overall", index=["task_id", "category"], columns="model_short")[col_order].round(3)
pivot.to_csv("raw/model-outputs/first-pass/comparison.csv")
print(pivot.to_string())
print()

# Model means: task-level and chunk-level
task_means = task_level.groupby("model_short")[AXES].mean().round(3).loc[col_order]
chunk_means = clean.groupby("model_short")[[f"{a}_mean" for a in AXES]].mean().round(3).loc[col_order]
chunk_means.columns = AXES
print("TASK-LEVEL MEANS (n=20):")
print(task_means.to_string())
print()
print("CHUNK-LEVEL MEANS (n=48):")
print(chunk_means.to_string())

task_level.to_parquet("raw/model-outputs/first-pass/task-level-scores.parquet", index=False)
task_means.to_csv("raw/model-outputs/first-pass/model-means-task-level.csv")
chunk_means.to_csv("raw/model-outputs/first-pass/model-means-chunk-level.csv")
PYEOF
```

**Outputs**:
- `raw/model-outputs/first-pass/comparison.csv` — task × model overall pivot (20 × 5)
- `raw/model-outputs/first-pass/task-level-scores.parquet` — per-(task, model, axis) means
- `raw/model-outputs/first-pass/model-means-task-level.csv` — 5 models × 6 axes summary
- `raw/model-outputs/first-pass/model-means-chunk-level.csv` — same but chunk-weighted (longer tasks pull more)

## Step 3: Fill in the study page's Results section

Edit `wiki/studies/vlm-computer-use-comparison.md`:
1. Paste the task-level means table into `## Results`
2. Paste the comparison.csv pivot (20 tasks × 5 models) — or link to the CSV
3. Write per-axis takeaways (which model is best on which axis, which axes are saturated)
4. Write per-category takeaways (browser vs computer, which models invert the pattern)
5. Pull judge rationales from `raw/model-outputs/first-pass/judge-scores-gemini25pro.parquet` for the lowest-scoring cells and quote them as representative failure-mode examples
6. Write `## Findings` with the headline sentence
7. Fill in `## Methodology → Known limitations` with the first-pass-specific items (secondary judge not yet run, n=20 CI, Molmo 2 at 1 FPS not 2 FPS, Gemini 3.x unreachable)

First pass output for reference:

> Task-level overall (n=20):
> - Gemini 2.5 Pro: 4.524
> - Gemini 2.5 Flash: 4.145
> - Gemma 4-31B dense: 3.824
> - Gemma 4-26B A4B MoE: 3.671
> - **Molmo 2-8B: 2.016**
>
> Molmo 2 fails by 2.5 rubric points — nearly half the full range. Empirical disconfirmation of the paper's "beat Gemini 3 Pro on video tracking" claim for computer-use content. Every axis except application_recognition collapses: text reading 1.87, action accuracy 1.18, task understanding 1.66, hallucination 1.21.

## Checklist

- [x] Primary judge-scores parquet exists at `raw/model-outputs/first-pass/judge-scores-gemini25pro.parquet` (239 fully scored / 1 partial / 0 failed on first pass)
- [x] `comparison.csv` produced with task-level pivot
- [x] Task-level and chunk-level mean CSVs produced
- [x] Study page Results + Findings sections filled in
- [ ] **Secondary judge on Gemini targets** (96 chunks × 3 samples = 288 calls, ~$3 via GPT-4o or Claude)
- [ ] Secondary judge results merged into the comparison pivot
- [ ] Reliability table (Spearman ρ per axis, primary vs secondary) added to the study page
- [ ] Self-preference gap flagged in Limitations if > 0.3 on any axis
- [ ] Commit the secondary judge additions

## Troubleshooting

- **`JSONDecodeError: Unterminated string` on ~half the rows**: `max_output_tokens` is too low. The committed script uses 5000; earlier 2500 hit this on ~50% of rows because dynamic thinking ate the budget before the structured JSON rationale finished.
- **`400 INVALID_ARGUMENT: The model does not support setting thinking_budget to 0`**: Pro variants require thinking. Use `thinking_budget=-1` (dynamic). Committed script has this correct.
- **`429 RESOURCE_EXHAUSTED` at 8 workers**: add backoff. Committed script does exponential backoff (8s base, 2× per retry, 4 attempts). If you're still rate-limited, drop `--workers 6` or lower.
- **Resume mode not skipping completed rows**: check that `--resume-from` points at the SAME file as `--out`. The script reads the existing parquet, identifies rows with `n_samples == 3`, skips them, judges only the partial rows, and merges back into `--out`. If `--out` is different from `--resume-from`, the merge step won't find the old rows and you'll double-judge.
- **Secondary judge needed but no OpenAI/Anthropic key**: use `vertex_ai/claude-opus-4-5` or `vertex_ai/claude-sonnet-4-5` if your Vertex AI project has access to Anthropic's Claude on the Vertex marketplace. Otherwise the reliability check stays open.
- **Spearman ρ < 0.6 on an axis**: that axis is unreliable. Report scores on it as descriptive, not comparative. First-pass 5-axis rubric specifically flags `application_recognition` as saturated (4.16-4.96 across all 5 models) — unlikely to reach ρ 0.6 against a secondary judge since there's no variance to correlate.

## Discoveries log

_Format: `YYYY-MM-DD HH:MM | discovery | mitigation`._

- `2026-04-10 20:30` | `max_output_tokens=2500` + dynamic thinking on Gemini 2.5 Pro truncates the structured JSON rationale mid-string on ~50% of rows (`JSONDecodeError: Unterminated string`). | Bumped to 5000 in `scripts/run_judge.py`. Truncation vanishes.
- `2026-04-10 20:32` | `thinking_budget=0` is rejected on Gemini 2.5 Pro with `400 INVALID_ARGUMENT`. | Use `thinking_budget=-1` (dynamic). Flash is the opposite — needs budget=0 or text output truncates at ~45 tokens (runbook 06 discovery).
- `2026-04-10 20:45` | 429 `RESOURCE_EXHAUSTED` on ~10% of calls at 8 concurrent workers against Vertex AI Gemini 2.5 Pro. | Added exponential backoff (base 8s, 2× per retry, 4 attempts). Post-fix: 0% 429 failures.
- `2026-04-10 20:50` | Initial run scored 115 fully / 108 partial / 17 failed due to the two issues above. Re-running the whole thing from scratch would waste the clean rows. | Added `--resume-from` mode: load existing parquet, skip rows with `n_samples == 3`, re-judge only the partial/failed rows, merge back into the same file. Resume pass brought 125 partial rows to 239 fully / 1 partial / 0 failed.
- `2026-04-10 21:10` | The reasoning-rich 5-axis rubric includes `application_recognition` which scored 4.16-4.96 across all 5 target models — saturated, non-discriminating. | Flag for rubric V2: drop or replace with finer sub-axes. `action_accuracy` also conflates type + order + timing — split into three sub-axes in V2.
- `2026-04-10 21:15` | `candidates_token_count` in Gemini 2.5 Pro usage metadata reports ONLY the text output, not the thinking tokens. Invisible from SDK usage — they're billed separately. | Budget `max_output_tokens` for text + thinking combined. At the 5000-token setting the rationales fit comfortably with no further truncation observed.
- `2026-04-10 21:20` | Secondary judge on 20% subset (as planned) is NOT yet run. First-pass results are provisional on self-preference between Gemini 2.5 Pro as judge and Gemini 2.5 Pro / Flash as targets. | Open action item. Pre-registered limitation in the study page's Results section.
- `2026-04-11 10:40` | During the capability-ceiling pass 2 judge run, the script hit `239/240` fully-scored rows and then **hung for 10+ minutes on the final row**. The Python process was sleeping on a network socket in a ThreadPoolExecutor worker — the google-genai client had no default timeout, so a single stalled HTTPS request blocked the whole pool past the 6-minute max backoff budget. Killing the process at this stage would have lost all 239 rows because the existing script only wrote the parquet at the end. | **Two-part patch to `scripts/run_judge.py`**: (1) `REQUEST_TIMEOUT_SEC = 180.0` passed via `types.GenerateContentConfig(http_options=types.HttpOptions(timeout=int(REQUEST_TIMEOUT_SEC * 1000)))` — hard per-call timeout forces hung sockets to raise rather than block forever. (2) Incremental parquet save via a `save_incremental(results)` helper called inside the `as_completed` loop after each row — the parquet is rewritten to disk after every completed row, so if the tail hangs the pass loses one row at most, not all 239. Refactored `build_row_dict(idx, res)` so incremental and final saves share the same row-shape logic. Re-ran the ceiling judge after the patch: completed 240/240 in 2553s with zero loss.
- `2026-04-11 10:55` | First post-patch run of the ceiling judge went from row 1 → 240 with the parquet file visible on disk and growing after each row. Verified by watching `ls -la judge-scores-ceiling.parquet` size increase during the run. Incremental save working as designed. | No further action — confirmed robust.
