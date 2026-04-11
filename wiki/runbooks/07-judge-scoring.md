---
title: "Judge scoring: primary + reliability subset"
type: runbook
tags: [runbook, judge, llm-as-judge, reliability, scoring]
created: 2026-04-10
updated: 2026-04-10
execution_log: [2026-04-10 primary-complete]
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

- Runbook 06 (harness execution) complete — `raw-responses.parquet` with 100 rows
- Runbook 03 (dataset sampling) manifest has `reasoning_steps` per clip
- Vertex AI access working (runbook 01 + 02 or 02a)
- Optional: OpenAI API key or Anthropic API key for secondary judge

## The judge script

Create `scripts/judge_scoring.py`:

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

## Step 1: Run the judge

```bash
cd /var/home/Alberto-Codes/Projects/molmo-video-analyzer-kt
source .venv/bin/activate

python scripts/judge_scoring.py \
  --input raw/model-outputs/first-pass/raw-responses.parquet \
  --output raw/model-outputs/first-pass/judge-scores.parquet \
  --manifest raw/datasets/psai-first-pass/manifest.json \
  --primary-judge vertex_ai/gemini-2.5-pro \
  --secondary-judge openai/gpt-4o \
  --reliability-fraction 0.20 \
  --num-samples 3
```

**If you don't have an OpenAI API key**: drop `--secondary-judge`. You lose the reliability check — flag it explicitly in the study page's Limitations section.

**Alternative secondary judges**:
- `anthropic/claude-3-5-sonnet-20241022` — requires ANTHROPIC_API_KEY
- `anthropic/claude-opus-4-5` — expensive, only if quality-first matters

**Expected runtime**: ~30-45 min (100 primary × 3 samples × ~5s each + 20 secondary × 1 sample × ~5s each).

**Cost estimate**: 300 primary calls × ~17k tokens × $1.25/1M (Gemini 2.5 Pro input) = ~$6 input + ~$2 output = **~$8 for primary judge**. Secondary: ~$0.50. Total: **~$8-10**.

## Step 2: Build the final comparison table

```python
python <<'PYEOF'
import pandas as pd

judge_df = pd.read_parquet("raw/model-outputs/first-pass/judge-scores.parquet")
primary = judge_df[judge_df["judge"] == "primary"]

# Overall comparison: mean + std per model per axis
comparison = (
    primary.groupby("model")
    .agg({
        "action_accuracy_mean": "mean",
        "goal_understanding_mean": "mean",
        "ui_recognition_mean": "mean",
        "temporal_grounding_mean": "mean",
        "hallucination_mean": "mean",
        "overall_mean": "mean",
    })
    .round(2)
    .sort_values("overall_mean", ascending=False)
)
print("=" * 80)
print("Final comparison — mean scores per model")
print("=" * 80)
print(comparison.to_string())

comparison.to_csv("raw/model-outputs/first-pass/comparison.csv")

# Per-clip type breakdown
print("\n\n=== Browser clips ===")
browser = primary[primary["clip_type"].isin(["browser", "Browser", "web"])]
print(browser.groupby("model")["overall_mean"].mean().round(2).sort_values(ascending=False))

print("\n=== Desktop clips ===")
desktop = primary[primary["clip_type"].isin(["desktop", "Desktop", "app"])]
print(desktop.groupby("model")["overall_mean"].mean().round(2).sort_values(ascending=False))

# Reliability check (if secondary judge ran)
secondary = judge_df[judge_df["judge"] == "secondary"]
if len(secondary) > 0:
    print("\n\n=== Self-preference check (Gemini judging Gemini targets) ===")
    gemini_targets = primary[primary["model"].str.startswith("gemini")]
    gemini_targets_in_rel = gemini_targets[gemini_targets["in_reliability_subset"]]
    if len(gemini_targets_in_rel) > 0:
        sec_for_gemini = secondary[secondary["model"].str.startswith("gemini")]
        primary_mean = gemini_targets_in_rel["overall_mean"].mean()
        secondary_mean = sec_for_gemini["overall_mean"].mean()
        gap = primary_mean - secondary_mean
        print(f"Primary judge mean on Gemini targets: {primary_mean:.2f}")
        print(f"Secondary judge mean on Gemini targets: {secondary_mean:.2f}")
        print(f"Gap: {gap:+.2f}  {'⚠ SUSPICIOUS (>0.3)' if abs(gap) > 0.3 else '✓ acceptable'}")
PYEOF
```

**Expected output**: a ranked comparison table, plus browser/desktop breakdowns, plus the self-preference check.

## Step 3: Fill in the study page's Results section

Edit `wiki/studies/vlm-computer-use-comparison.md` — the `## Results` section. Include:

1. **The comparison table** (copy from `comparison.csv`)
2. **Judge reliability summary**: mean Spearman ρ across axes, any axis with ρ < 0.6 flagged
3. **Self-preference check**: primary vs secondary judge mean on Gemini targets. Any gap > 0.3 pp documented
4. **Per-clip-type breakdown**: browser vs desktop
5. **Notable per-clip failures**: eyeball the lowest-scoring (clip, model) cells and document interesting failure modes
6. **Per-axis winners**: which model is best on which axis

Then fill in the `## Findings` section with the headline sentence — something like:

> "Gemini 3.1 Pro led across all 5 axes with overall mean 4.2/5, followed by Molmo 2-8B at 3.8/5 on the strength of its temporal grounding, with Gemma 4-26B A4B at 3.5/5 and Gemma 4-31B at 3.6/5. The gap between the strongest open model (Molmo 2-8B) and the frontier closed model (Gemini 3.1 Pro) was 0.4 points on the 1-5 scale."

...or whatever the data actually shows.

## Checklist

- [ ] `judge-scores.parquet` exists and has 100+ rows
- [ ] Primary judge completed without error on all rows (or retries ran)
- [ ] Secondary judge completed on 20% subset
- [ ] `comparison.csv` produced with ranked models
- [ ] Per-clip-type breakdown produced
- [ ] Self-preference check performed and documented
- [ ] Study page Results section filled in
- [ ] Study page Findings section filled in with headline sentence
- [ ] Commit everything to git

**All ticked?** → study is done. Write up, post to upstream, call it a day.

## Troubleshooting

- **Primary judge returns invalid JSON consistently**: the judge prompt's `response_format` schema may have unsupported features for Gemini 2.5 Pro. Simplify the `JudgeScores` schema (e.g. drop the `rationale` fields, accept just integers) and re-run
- **Secondary judge costs more than expected**: drop to `openai/gpt-4o-mini` or `anthropic/claude-3-5-haiku-latest` for the reliability subset
- **Self-preference gap > 0.5 on Gemini targets**: flag clearly in the study Limitations. Consider re-running the comparison with Gemini EXCLUDED from the target list and only in the judge role, to isolate the measurement
- **Spearman ρ < 0.5 on one axis**: that axis is unreliable. Report scores on that axis as descriptive only, not comparative
- **LiteLLM response_format not passed through for Vertex AI**: upgrade LiteLLM; verify with a text-only judge smoke test first
- **Raw samples in judge-scores.parquet look weird**: inspect via `pd.read_parquet(...).iloc[0]["raw_samples"]` — the judge may be refusing to score certain outputs (e.g. when the target model returned nothing)

## Discoveries log

- (empty — first execution pending)
