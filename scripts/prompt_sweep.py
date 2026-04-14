"""Prompt variant sweep with programmatic scorer.

Bypasses gepa-adk — simple Python loop over prompt variants, scored
deterministically by the programmatic scorer against ground-truth events.

Tests specific hypotheses about what prompt elements help Molmo 2-4B
on computer-use video, scored by action matching not LLM rubric.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

from scripts.adk_molmo_compat import MolmoFriendlyLiteLlm
from scripts.programmatic_scorer import extract_ground_truth, score_output

MANIFEST = REPO / "raw/datasets/psai-fresh-test/fresh_test_manifest.json"

# Prompt variants testing specific hypotheses
PROMPTS = {
    "evolved_full": """You are a senior technical writer documenting a computer task from a screen recording. Produce a precise, step-by-step forensic description of what the user does.

## What to produce
Write a numbered, step-by-step description of every distinct user action. Each step: one sentence naming the exact UI element.
For each step include: the application window in focus, the exact action, the target, the observable outcome.

## Rules
- One action per step. Quote on-screen text in double quotes.
- If text is too small to read, say "(text not legible)".
- Present tense. Max 15 steps. Never repeat an action.
- Focus on the task goal; avoid irrelevant UI elements or background details.
- Do NOT describe frame-by-frame movements — only actions with visible effects.

## Before steps
Overview paragraph: app(s), OS, overall goal, approximate duration.

## After steps
Write END OF RECORDING.

Do not speculate. Prefer fewer correct steps over more speculative ones.""",

    "minimal_grounded": """Describe what the user does in this screen recording. List only actions you can clearly see happening. Name the application and any text you can read. Do not guess or invent actions you cannot see. Keep it under 10 steps.""",

    "app_focused": """You are watching a screen recording of a computer task. Your job is to identify:
1. What application or website is being used (name it exactly)
2. What the user is trying to accomplish
3. The specific sequence of clicks, typing, and scrolling actions

Only report what you can clearly see. If you cannot read text on screen, say so. Do not invent or guess any details. Maximum 12 steps.""",

    "anti_hallucination": """Watch this screen recording carefully. Report ONLY what you can see with certainty.

CRITICAL RULES:
- If you cannot read text clearly, write "(unclear)" — do NOT guess
- If you are unsure whether an action occurred, do NOT include it
- Name the application ONLY if you can read its title bar or icon clearly
- Describe actions ONLY if you can see the mouse cursor performing them
- Maximum 10 steps. Zero tolerance for guessing.

Format: numbered steps, one action per step.""",

    "structured_simple": """Application: [name the app or website you see]
Task: [what is the user trying to do]
Steps:
1. [first action]
2. [second action]
...

Rules: Only list actions you can clearly see. Say "(unclear)" for any text you cannot read. Maximum 10 steps.""",
}


async def run_one(instruction: str, item: dict) -> str:
    agent = LlmAgent(
        name="molmo_sweep",
        model=MolmoFriendlyLiteLlm(
            model="hosted_vllm/allenai/Molmo2-4B",
            api_base="http://127.0.0.1:8100/v1",
            api_key="EMPTY",
            temperature=0.0,
        ),
        instruction=instruction,
    )
    runner = InMemoryRunner(agent=agent, app_name="sweep")
    session = await runner.session_service.create_session(app_name="sweep", user_id="u")
    video_bytes = Path(item["chunk_path"]).read_bytes()
    msg = types.Content(role="user", parts=[
        types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
        types.Part(text="Describe this screen recording."),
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
    print(f"Sweeping {len(PROMPTS)} prompt variants × {len(manifest)} clips at t=0")

    results = {}
    for name, prompt in PROMPTS.items():
        print(f"\n{'='*60}")
        print(f"PROMPT: {name} ({len(prompt)} chars)")
        print(f"{'='*60}")

        scores = []
        for item in manifest:
            try:
                output = await run_one(prompt, item)
                gt = extract_ground_truth(item["events"])
                sc = score_output(output, gt)
                scores.append(sc)
                cat = item["category"][:7]
                print(f"  [{cat}] app={sc['app_recall']:.2f} act={sc['action_recall']:.2f} hall={sc['n_hallucinated']} comp={sc['composite']:.3f}")
            except Exception as e:
                print(f"  ERROR: {str(e)[:80]}")
                scores.append({"app_recall": 0, "action_recall": 0, "composite": 0, "n_hallucinated": 0})

        avg = {k: sum(s[k] for s in scores) / len(scores)
               for k in ["app_recall", "action_recall", "composite", "n_hallucinated"]}
        results[name] = avg
        print(f"  AVG: app={avg['app_recall']:.3f} act={avg['action_recall']:.3f} comp={avg['composite']:.3f} hall={avg['n_hallucinated']:.1f}")

    print(f"\n{'='*60}")
    print("PROMPT SWEEP RESULTS (all at t=0, Molmo 2-4B)")
    print(f"{'='*60}")
    print(f"{'Prompt':<25} {'Chars':>5} {'App':>6} {'Act':>6} {'Hall':>6} {'Comp':>8}")
    for name, avg in sorted(results.items(), key=lambda x: -x[1]["composite"]):
        print(f"{name:<25} {len(PROMPTS[name]):>5} {avg['app_recall']:>6.3f} {avg['action_recall']:>6.3f} {avg['n_hallucinated']:>6.1f} {avg['composite']:>8.3f}")

    # Save
    out_file = REPO / "raw/datasets/psai-fresh-test/prompt_sweep_results.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
