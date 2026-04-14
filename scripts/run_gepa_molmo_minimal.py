"""Minimal gepa-adk evolve() run against Molmo 2-4B.

Goal: validate the end-to-end wiring (ADK LlmAgent + MolmoFriendlyLiteLlm +
gepa-adk evolve loop + Ollama reflection + Ollama critic) with a 1-iteration
config before scaling up to the real capability-ceiling pass-3 experiment.

Expected topology for this run:
- Target: Molmo 2-4B via local vLLM container on http://127.0.0.1:8100/v1
  (wrapped with MolmoFriendlyLiteLlm to collapse ADK's system message)
- Critic: Ollama llama3:8b wrapped with LiteLlm, scored via SimpleCriticOutput
- Reflection: Ollama gpt-oss:20b (gepa-adk default)
- Trainset: 2 psai video chunks, ~60s each

This is a *wiring* test, not a quality test. Success criteria:
- evolve() returns an EvolutionResult without crashing
- result.evolved_components["instruction"] is a non-empty string
- At least one iteration completes (even if the new candidate isn't accepted)
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Ensure local scripts/ is importable for the compat shim
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

from gepa_adk import (
    EvolutionConfig,
    SIMPLE_CRITIC_INSTRUCTION,
    SimpleCriticOutput,
    evolve,
)

from scripts.adk_molmo_compat import MolmoFriendlyLiteLlm


MOLMO_API_BASE = "http://127.0.0.1:8100/v1"
MOLMO_MODEL = "hosted_vllm/allenai/Molmo2-4B"

# Same Ollama host as the main workstation
OLLAMA_CRITIC_MODEL = "ollama_chat/llama3:8b"

# Short seed instruction — evolve() will try to improve this.
SEED_INSTRUCTION = (
    "You are a video-analysis assistant. Watch the provided video and write "
    "a detailed description of what happens. Cover the application on screen, "
    "any visible text, user actions in order, the current state of the UI, "
    "and the apparent goal of the task."
)

# Trainset: 2 psai chunks already on disk
CHUNK_DIR = Path("/home/Alberto-Codes/Projects/molmo-video-analyzer/data/kt-chunks")
TRAINSET = [
    {
        "input": "Describe this computer-use recording.",
        "videos": [str(CHUNK_DIR / "cm99f660w0013ue0uqowr64n0_chunk00.mp4")],
    },
    {
        "input": "Describe this computer-use recording.",
        "videos": [str(CHUNK_DIR / "cm9egbkl7005n0e0v8p13z4ye_chunk00.mp4")],
    },
]


def build_target() -> LlmAgent:
    return LlmAgent(
        name="molmo2_4b_target",
        model=MolmoFriendlyLiteLlm(
            model=MOLMO_MODEL,
            api_base=MOLMO_API_BASE,
            api_key="EMPTY",
        ),
        instruction=SEED_INSTRUCTION,
    )


def build_critic() -> LlmAgent:
    return LlmAgent(
        name="ollama_simple_critic",
        model=LiteLlm(model=OLLAMA_CRITIC_MODEL),
        instruction=SIMPLE_CRITIC_INSTRUCTION,
        output_schema=SimpleCriticOutput,
    )


async def main() -> None:
    target = build_target()
    critic = build_critic()

    config = EvolutionConfig(
        max_iterations=1,
        patience=1,
        max_concurrent_evals=1,
        seed=42,
        # reflection_model stays at default ollama_chat/gpt-oss:20b
    )

    print(f"[gepa-minimal] target={MOLMO_MODEL} critic={OLLAMA_CRITIC_MODEL}")
    print(f"[gepa-minimal] trainset size={len(TRAINSET)}")
    print(f"[gepa-minimal] max_iterations={config.max_iterations} patience={config.patience}")

    result = await evolve(
        agent=target,
        trainset=TRAINSET,
        critic=critic,
        config=config,
    )

    print("=" * 60)
    print("[gepa-minimal] evolve() completed")
    print(f"  evolved keys: {list(result.evolved_components.keys())}")
    evolved = result.evolved_components.get("instruction", "")
    print(f"  instruction length: {len(evolved)} chars")
    print(f"  instruction preview: {evolved[:300]!r}")
    print(f"  full result type: {type(result).__name__}")


if __name__ == "__main__":
    asyncio.run(main())
