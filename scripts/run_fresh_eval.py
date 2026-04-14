"""Run Molmo 2 on the 5 fresh psai clips and score with programmatic scorer.

Standalone script (no gepa-adk/Ollama needed). Parameterized via env vars:
  MOLMO_MODEL    default: hosted_vllm/allenai/Molmo2-4B
  MOLMO_API_BASE default: http://127.0.0.1:8100/v1
  TEMPERATURE    default: 0.0
  LABEL          default: auto-generated from env

Usage:
  LABEL=4B_4096 python scripts/run_fresh_eval.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

from scripts.adk_molmo_compat import MolmoFriendlyLiteLlm
from scripts.programmatic_scorer import extract_ground_truth, score_output

MOLMO_MODEL = os.environ.get("MOLMO_MODEL", "hosted_vllm/allenai/Molmo2-4B")
MOLMO_API_BASE = os.environ.get("MOLMO_API_BASE", "http://127.0.0.1:8100/v1")
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))
LABEL = os.environ.get("LABEL", f"{MOLMO_MODEL.split('/')[-1]}_t{TEMPERATURE}")

MANIFEST = REPO / "raw/datasets/psai-fresh-test/fresh_test_manifest.json"

PROMPT = """You are a senior technical writer documenting a computer task from a screen recording. Produce a precise, step-by-step forensic description of what the user does, as if you were writing a Standard Operating Procedure that another person could follow exactly.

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
- Quote any on-screen text you reference, using double quotes.
- If text is too small to read confidently, say `"(text not legible)"` rather than guessing.
- Use present tense ("user clicks...") not past tense.
- **Do NOT describe individual frame-by-frame movements or unnecessary actions.** Only document actions with visible effects on the UI.
- **Focus on the task goal; avoid describing irrelevant UI elements or background details.**
- **Keep the description to 15 steps or fewer.** If more than 15 distinct actions are visible, summarize the remaining actions in a single closing step. Never repeat the same action description.

## Before the numbered steps

First provide a short **overview paragraph** (2-3 sentences) stating:
- What application(s) and OS are visible.
- The apparent overall goal of the task.
- The approximate total duration of the recording.

## At the end

After the final numbered step, write `END OF RECORDING` on its own line.

Do not speculate beyond the visual evidence. If you are unsure whether an action occurred, do not include it. Prefer fewer correct steps over more speculative ones."""


async def run_one(item):
    agent = LlmAgent(
        name="molmo_eval",
        model=MolmoFriendlyLiteLlm(
            model=MOLMO_MODEL,
            api_base=MOLMO_API_BASE,
            api_key="EMPTY",
            temperature=TEMPERATURE,
        ),
        instruction=PROMPT,
    )
    runner = InMemoryRunner(agent=agent, app_name="eval")
    session = await runner.session_service.create_session(app_name="eval", user_id="u")
    video_bytes = Path(item["chunk_path"]).read_bytes()
    msg = types.Content(role="user", parts=[
        types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
        types.Part(text="Describe this 60-second computer-use recording."),
    ])
    out = ""
    async for event in runner.run_async(user_id="u", session_id=session.id, new_message=msg):
        if event.content and event.content.parts:
            for p in event.content.parts:
                if p.text:
                    out += p.text
    return out


async def main():
    manifest = json.loads(MANIFEST.read_text())
    print(f"[{LABEL}] {len(manifest)} clips, model={MOLMO_MODEL}, t={TEMPERATURE}")

    all_scores = []
    for item in manifest:
        output = await run_one(item)
        gt = extract_ground_truth(item["events"])
        sc = score_output(output, gt)
        all_scores.append(sc)
        cat = item["category"][:7]
        print(f"  [{cat}] app={sc['app_recall']:.2f} act={sc['action_recall']:.2f} hall={sc['n_hallucinated']} comp={sc['composite']:.3f} len={len(output)}")

    avg = {k: sum(s[k] for s in all_scores) / len(all_scores)
           for k in ["app_recall", "action_recall", "composite", "n_hallucinated"]}
    print(f"  [{LABEL}] AVG app={avg['app_recall']:.3f} act={avg['action_recall']:.3f} comp={avg['composite']:.3f} hall={avg['n_hallucinated']:.1f}")

    # Append to results log
    results_file = REPO / "raw/datasets/psai-fresh-test/sweep_results.jsonl"
    with open(results_file, "a") as f:
        f.write(json.dumps({"label": LABEL, **avg}) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
