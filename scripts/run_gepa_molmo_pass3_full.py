"""FULL-SCALE pass-3 gepa-adk evolution run against Molmo 2-4B on the local RTX 4090.

Follow-up to the 2026-04-11 scaled-down validation runs. Using the winning
configuration from run 3 (gemma3:27b reflector + llama3:8b critic), bumped to
the full first-pass 20-task manifest split 12 train / 8 val with a 5-iteration
evolution budget.

Run topology (all local to workstation):
  Target      Molmo 2-4B via vLLM OpenAI-compat on 127.0.0.1:8100
              (wrapped with MolmoFriendlyLiteLlm for ADK system-message
              collapsing workaround)
  Critic      Ollama llama3:8b wrapped as LiteLlm; uses a 5-axis rubric
              instruction derived from scripts/run_judge.py; receives the
              model output + ground-truth task_name + filtered events log
              as "expected" and returns a 0-1 score + feedback
  Reflection  Ollama gemma3:27b via partial CPU offload (run 3 winner)
  Trainset    12 psai chunk00s (6 BROWSER + 6 COMPUTER, task ids 1-12)
  Valset      8 psai chunk00s (4 BROWSER + 4 COMPUTER, task ids 13-20)
  Seed        The pass-2 forensic_v3 prompt (best hand-written baseline)
  Budget      max_iterations=5, patience=3, max_concurrent_evals=2, seed=42

Output: raw/gepa-pass3/full_run_<timestamp>.json with the EvolutionResult +
evolved instruction + trainset/valset ids.

Wall-time estimate: ~2 hours. Each iteration is ~15-20 min (reflection call
2-5 min via CPU offload + 12 train evaluations + 8 val evaluations at 30-70s
each).

NOT comparable to the pass-2 baseline score of Molmo 2-8B forensic_v3=2.049
(Gemini 2.5 Pro judge). This is a Molmo 2-4B + llama3:8b text-critic ceiling
study; the winner should be re-scored on the real judge separately.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

from gepa_adk import (
    CriticOutput,
    EvolutionConfig,
    evolve,
)

from scripts.adk_molmo_compat import MolmoFriendlyLiteLlm


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
MOLMO_API_BASE = "http://127.0.0.1:8100/v1"
MOLMO_MODEL = "hosted_vllm/allenai/Molmo2-4B"

OLLAMA_CRITIC_MODEL = "ollama_chat/llama3:8b"
# Reflection: gemma3:27b-ctx16k, a custom Ollama model variant of gemma3:27b
# with num_ctx=16384 instead of the 4K default. Created via Modelfile to
# accommodate the full-scale reflection prompt, which exceeds 4K tokens with
# 12 trainset items + per-example feedback + events logs. The first attempt
# at the full-scale run failed with `EvolutionError: Reflection agent returned
# empty string` because the default 4K context truncated the reflection prompt.
# Winner of the three scaled-down validation runs (run 3, +0.109 per-item val)
# is the base model; this is the long-context follow-up using the same family.
OLLAMA_REFLECTION_MODEL = "ollama_chat/gemma3:27b-ctx16k"

MANIFEST = REPO / "raw/datasets/psai-first-pass/manifest.json"
CHUNK_DIR = REPO / "raw/datasets/psai-first-pass"  # chunk_path is relative to this

OUT_DIR = REPO / "raw/gepa-pass3"

# Events we keep when building the ground-truth summary (same set as run_judge.py)
SIGNIFICANT_EVENTS = {
    "click",
    "double_click",
    "right_click",
    "scroll",
    "key",
    "key_press",
    "window_focus",
}


# -----------------------------------------------------------------------------
# Seed instruction: the pass-2 forensic_v3 prompt (best hand-written Molmo baseline)
# -----------------------------------------------------------------------------
FORENSIC_V3_SEED = """You are a senior technical writer documenting a computer task from a screen recording. Produce a precise, step-by-step forensic description of what the user does, as if you were writing a Standard Operating Procedure that another person could follow exactly.

## What to produce

Write a **numbered, step-by-step description** of every distinct user action in the video. Each step should be one sentence and should name the exact UI element being interacted with.

For each step, include:

1. **The application window** currently in focus (app name + window title if visible)
2. **The exact action** performed (click, double-click, right-click, type, key press, scroll, drag, menu-open)
3. **The target** of the action (button label, field name, menu item, URL, file path) — quote text verbatim if you can read it
4. **The observable outcome** (what changed on screen after the action)

## Formatting rules

- Number each step starting from 1
- One action per step (don't combine "click X then type Y" into one step — that's two steps)
- Quote any on-screen text you reference, using double quotes
- If text is too small to read confidently, say `"(text not legible)"` rather than guessing
- Use present tense ("user clicks...") not past tense
- Do NOT describe individual frame-by-frame movements — only actions with visible effects on the UI

## Before the numbered steps

First provide a short **overview paragraph** (2-3 sentences) stating:
- What application(s) and OS are visible
- The apparent overall goal of the task
- The approximate total duration of the recording

## At the end

After the final numbered step, write `END OF RECORDING` on its own line.

Do not speculate beyond the visual evidence. If you are unsure whether an action occurred, do not include it. Prefer fewer correct steps over more speculative ones."""


# -----------------------------------------------------------------------------
# Critic: 5-axis rubric adapted for text-only scoring (no video access)
# -----------------------------------------------------------------------------
CRITIC_INSTRUCTION = """You are a rigorous evaluator grading a vision-language model's written description of a 60-second computer-use screen recording.

You will be given:
- The input prompt sent to the model
- The model's written description (what you are grading)
- The ground-truth task_name and a filtered log of significant user actions (clicks, key presses, scrolls, window focus changes) that actually happened in the clip, each stamped with the relative time in seconds

You do NOT see the video itself. Treat the events log as the source of truth for what the user did.

Grade the model's description on the following 5 axes, each as an integer 1-5:

1. application_recognition — Do the apps/windows the model names match the app_name / window_title fields in the events log? (5 = perfect match, 1 = wrong app)
2. text_reading — Are any quoted strings in the description consistent with the available ground truth (task_name, window titles, key presses)? (5 = quoted text is consistent; 1 = fabricated / contradicted text). You can only partially verify this without the video — be generous when strings are plausible and penalize only obvious fabrication.
3. action_accuracy — Do the described user actions align with the action types and order in the events log? (5 = described actions map cleanly onto the events; 1 = actions don't correspond at all)
4. task_understanding — Does the model's stated overall goal match task_name? (5 = matches; 1 = misses entirely)
5. hallucination_absence — Does the description avoid inventing actions or elements that have no support in task_name or events? (5 = no invention; 1 = heavy invention)

Also provide an overall score (float 0.0-1.0). Compute it as the mean of the 5 axes, rescaled: (mean - 1) / 4.

Your response MUST conform to the CriticOutput JSON schema. Put the rescaled overall in `score`. Put the per-axis integer scores in `dimension_scores` with keys: application_recognition, text_reading, action_accuracy, task_understanding, hallucination_absence. Put a one-paragraph narrative explanation in `feedback` that names the biggest specific issue and cites text from the model output. In `actionable_guidance`, write 1-2 sentences on how the instruction should change to improve the weakest axis.

Be specific and cite passages. Do not be lenient — the default state is 3/5, and you should move scores away from 3 only when you have concrete evidence."""


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def slice_events_to_chunk(task: dict, chunk: dict) -> list[dict]:
    """Filter raw events to the chunk time window, same logic as run_judge.py."""
    raw = task.get("events")
    events = json.loads(raw) if isinstance(raw, str) else (raw or [])
    t0 = task.get("events_t0", 0.0)
    win_lo = t0 + chunk["start_sec"]
    win_hi = t0 + chunk["end_sec"]
    out: list[dict] = []
    for e in events:
        ts = e.get("time_stamp")
        if ts is None or ts < win_lo or ts >= win_hi:
            continue
        if e.get("action") not in SIGNIFICANT_EVENTS:
            continue
        e_rel = dict(e)
        e_rel["time_stamp"] = round(ts - win_lo, 2)
        out.append(e_rel)
    return out


def format_events(events: list[dict], max_events: int = 60) -> str:
    if not events:
        return "(no significant click/key/scroll events in this time window)"
    lines = []
    for e in events[:max_events]:
        t = e["time_stamp"]
        parts = [f"{t:6.2f}s", e.get("action", "?")]
        if e.get("button"):
            parts.append(f"btn={e['button']}")
        if e.get("key"):
            parts.append(f"key={e['key']}")
        if e.get("app_name"):
            parts.append(f"app={e['app_name']}")
        wt = e.get("window_title") or ""
        if wt:
            if len(wt) > 60:
                wt = wt[:57] + "..."
            parts.append(f'win="{wt}"')
        lines.append(" ".join(parts))
    suffix = ""
    if len(events) > max_events:
        suffix = f"\n... [{len(events) - max_events} more events truncated]"
    return "\n".join(lines) + suffix


def build_expected(task: dict, chunk: dict) -> str:
    """Ground-truth summary passed to the critic as `expected`."""
    events = slice_events_to_chunk(task, chunk)
    events_str = format_events(events)
    return (
        f"task_name: {task['task_name']}\n"
        f"category: {task.get('category', '?')}\n"
        f"chunk window: {chunk['start_sec']:.1f}s – {chunk['end_sec']:.1f}s\n"
        f"event_count (significant): {len(events)}\n\n"
        f"events log (significant actions only, timestamps normalized to chunk start):\n"
        f"{events_str}"
    )


def build_trainset_valset() -> tuple[list[dict], list[dict]]:
    """Pick 12 trainset + 8 valset chunks from the full psai manifest.

    Selection is deterministic and category-balanced: BROWSER_TASK ids 1-6
    into train, 7-10 into val; COMPUTER_TASK ids 11-16 into train, 17-20 into
    val. This gives 6+6 train / 4+4 val = 12+8 = 20 total, reusing the entire
    first-pass manifest. chunk00 only (one representative chunk per task).
    """
    manifest = json.loads(MANIFEST.read_text())
    tasks = manifest["tasks"]

    browser_items: list[dict] = []
    computer_items: list[dict] = []

    for task in tasks:
        for chunk in task.get("chunks", []):
            if chunk.get("chunk_idx", 0) != 0:
                continue
            chunk_path = CHUNK_DIR / chunk["chunk_path"]
            if not chunk_path.exists():
                continue
            item = {
                "input": f"Describe this 60-second computer-use recording for task: {task['task_name']}",
                "videos": [str(chunk_path)],
                "expected": build_expected(task, chunk),
                "_task_id": task["id"],
                "_task_name": task["task_name"],
                "_category": task.get("category"),
                "_chunk_path": str(chunk_path),
            }
            if task.get("category") == "BROWSER_TASK":
                browser_items.append(item)
            elif task.get("category") == "COMPUTER_TASK":
                computer_items.append(item)
            break  # only chunk00 per task

    if len(browser_items) < 10 or len(computer_items) < 10:
        raise RuntimeError(
            f"Need 10 BROWSER + 10 COMPUTER chunk00s, got "
            f"{len(browser_items)} BROWSER / {len(computer_items)} COMPUTER"
        )

    # 6 browser + 6 computer = 12 train; 4 browser + 4 computer = 8 val
    trainset = browser_items[:6] + computer_items[:6]
    valset = browser_items[6:10] + computer_items[6:10]
    return trainset, valset


def strip_metadata(items: list[dict]) -> list[dict]:
    """gepa-adk validates on ALL keys; drop our _-prefixed metadata."""
    return [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]


# -----------------------------------------------------------------------------
# Agents
# -----------------------------------------------------------------------------
def _load_seed_instruction() -> str:
    """Load the seed instruction from a prior run's JSON or fall back to FORENSIC_V3_SEED.

    Set SEED_FROM_RUN=/path/to/full_run_*.json to continue evolution from
    that run's evolved_instruction (with reflector frame header stripped).
    """
    seed_from = os.environ.get("SEED_FROM_RUN")
    if seed_from:
        data = json.loads(Path(seed_from).read_text())
        evolved = data["evolved_instruction"]
        # Strip reflector frame header if present
        if evolved.startswith("## Component Text to Improve"):
            evolved = evolved.split("\n\n", 1)[1]
        print(f"[gepa-pass3] SEEDING from prior run: {seed_from}")
        print(f"[gepa-pass3] seed preview: {evolved[:120]!r}")
        return evolved
    return FORENSIC_V3_SEED


def build_target() -> LlmAgent:
    return LlmAgent(
        name="molmo2_4b_pass3_full",
        model=MolmoFriendlyLiteLlm(
            model=MOLMO_MODEL,
            api_base=MOLMO_API_BASE,
            api_key="EMPTY",
        ),
        instruction=_load_seed_instruction(),
    )


def build_critic() -> LlmAgent:
    return LlmAgent(
        name="rubric_5axis_critic",
        model=LiteLlm(model=OLLAMA_CRITIC_MODEL),
        instruction=CRITIC_INSTRUCTION,
        output_schema=CriticOutput,
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = OUT_DIR / f"full_run_{run_id}.json"

    trainset_full, valset_full = build_trainset_valset()
    print(f"[gepa-pass3] trainset: {len(trainset_full)} clips")
    for item in trainset_full:
        print(f"  - {Path(item['_chunk_path']).name}  [{item['_category']}]  {item['_task_name'][:70]}")
    print(f"[gepa-pass3] valset: {len(valset_full)} clips")
    for item in valset_full:
        print(f"  - {Path(item['_chunk_path']).name}  [{item['_category']}]  {item['_task_name'][:70]}")

    trainset = strip_metadata(trainset_full)
    valset = strip_metadata(valset_full)

    target = build_target()
    critic = build_critic()

    config = EvolutionConfig(
        max_iterations=5,
        patience=3,
        max_concurrent_evals=2,
        seed=int(os.environ.get("GEPA_SEED", "42")),
        reflection_model=OLLAMA_REFLECTION_MODEL,
    )

    print(f"[gepa-pass3] target={MOLMO_MODEL}")
    print(f"[gepa-pass3] critic={OLLAMA_CRITIC_MODEL}")
    print(f"[gepa-pass3] reflection={config.reflection_model}")
    print(f"[gepa-pass3] max_iterations={config.max_iterations} patience={config.patience}")
    print(f"[gepa-pass3] output: {out_file}")
    print("=" * 60)

    result = await evolve(
        agent=target,
        trainset=trainset,
        valset=valset,
        critic=critic,
        config=config,
    )

    evolved = result.evolved_components.get("instruction", "")
    print("=" * 60)
    print("[gepa-pass3] evolve() completed")
    print(f"  evolved keys:        {list(result.evolved_components.keys())}")
    print(f"  evolved length:      {len(evolved)} chars")
    print(f"  evolved preview:     {evolved[:200]!r}")

    # Persist full result + evolved instruction to disk
    payload = {
        "run_id": run_id,
        "target": MOLMO_MODEL,
        "critic": OLLAMA_CRITIC_MODEL,
        "reflection": config.reflection_model,
        "max_iterations": config.max_iterations,
        "patience": config.patience,
        "seed": config.seed,
        "trainset_ids": [item["_task_id"] for item in trainset_full],
        "valset_ids": [item["_task_id"] for item in valset_full],
        "seed_instruction": target.instruction,
        "seed_from_run": os.environ.get("SEED_FROM_RUN", "forensic_v3"),
        "evolved_instruction": evolved,
        "result_type": type(result).__name__,
    }

    # Best-effort serialization of additional EvolutionResult fields
    for attr in (
        "trainset_score",
        "valset_score",
        "original_score",
        "final_score",
        "improvement",
        "total_iterations",
        "accepted_candidates",
    ):
        if hasattr(result, attr):
            try:
                val = getattr(result, attr)
                json.dumps(val)  # probe serializable
                payload[attr] = val
            except (TypeError, ValueError):
                payload[attr] = repr(getattr(result, attr))

    out_file.write_text(json.dumps(payload, indent=2))
    print(f"[gepa-pass3] wrote {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
