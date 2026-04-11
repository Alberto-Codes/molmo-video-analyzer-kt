---
title: "gepa-adk"
type: entity
tags: [gepa-adk, evolution, prompt-engineering, google-adk, multimodal, video, alberto-package, capability-ceiling]
created: 2026-04-11
updated: 2026-04-11
sources: [gepa-adk-research]
---

# gepa-adk

**Alberto's own package for evolving Google ADK agent instructions via genetic algorithm + critic-based scoring + Pareto frontier selection.** Built on top of the [GEPA paper](https://arxiv.org/abs/2507.19457) (Generalized Evolutionary Prompt-programming Architecture) with an ADK-native API.

**Discovered in the kt on 2026-04-11**, immediately after the [capability-ceiling study](../studies/vlm-computer-use-capability-ceiling.md) failed with hand-written per-model prompts. This package is literally the missing tool for that study — instead of hand-writing prompts, evolve them against the existing judge rubric and see whether the "bad prompts" or "rubric-ceiling" explanation is correct.

**Package**: [`gepa-adk` on PyPI](https://pypi.org/project/gepa-adk/)
**Source**: [github.com/Alberto-Codes/gepa-adk](https://github.com/Alberto-Codes/gepa-adk)
**Docs**: [alberto-codes.github.io/gepa-adk](https://alberto-codes.github.io/gepa-adk/)
**Version**: 2.1.0 (as of 2026-04-11)
**License**: Apache 2.0
**Python**: 3.12+

## What it is

GEPA-ADK evolves the text of `LlmAgent.instruction` (and optionally output schemas, generation configs, multi-agent group instructions, and workflow structures) by:

1. Taking an agent with a baseline instruction
2. Running the agent on a trainset of inputs
3. Scoring each output via a critic (another `LlmAgent` with a structured output schema)
4. Using the scores + critic feedback to propose mutations of the instruction
5. Keeping Pareto-optimal candidates across iterations
6. Returning the best evolved instruction + score history

The critic is itself a configurable LlmAgent — you can use preset rubrics (`SIMPLE_CRITIC_INSTRUCTION`, `ADVANCED_CRITIC_INSTRUCTION`, `ACCURACY_CRITIC_INSTRUCTION`, etc.) or supply a custom one with any Pydantic `output_schema`.

## Why it matters to the kt

The [capability-ceiling study](../studies/vlm-computer-use-capability-ceiling.md) just concluded with a negative result: hand-written per-model prompts made every model except Molmo 2 WORSE than the first-pass generic prompt. The study's findings section proposed three alternate explanations:

1. **Judge-rubric bias** — the rubric rewards confident inference over grounded refusal, and the ceiling prompts' grounding rules fought the rubric
2. **Prompt-specificity** — the specific prompts we hand-wrote were just bad, and better ones exist
3. **Ceiling-vs-cooperation** — per-model tuning structurally reduces output density

**GEPA-ADK directly adjudicates (1) vs (2).** If you evolve candidate prompts against the existing 5-axis judge as the critic, the evolution loop finds whatever prompts maximize the judge's score. If the evolved prompts beat the first-pass generic, explanation 2 is supported (there's still headroom, we just couldn't write it by hand). If they don't, explanation 1 is supported (the rubric is the ceiling, not the prompt).

**This is the pass-3 experiment the kt needs** — committed as a pre-registered sketch in the [raw/gepa-adk-research.md](../../raw/gepa-adk-research.md) research notes under "Concrete sketch of 'capability-ceiling pass 3'".

## Runtime stack

| Component | Choice |
|---|---|
| Language | Python 3.12+ |
| Foundation | [Google ADK](https://google.github.io/adk-docs/) `>=1.20.0` — uses real `LlmAgent`, `Runner`, `DatabaseSessionService` objects |
| Transport | [LiteLLM](litellm.md) `>=1.80.13` — any model LiteLLM supports works as target or critic (Vertex AI Gemini, `hosted_vllm/`, Ollama, OpenAI, Anthropic, etc.) |
| Session persistence | Optional `DatabaseSessionService` via ADK — SQLite by default, queryable post-hoc |
| Async | `nest_asyncio>=1.6.0` — core engine is `AsyncGEPAEngine`, sync wrappers (`run_sync`, `evolve_sync`) use nest_asyncio for Jupyter compat |
| Logging | `structlog>=25.5.0` |
| Architecture | Hexagonal: `domain/` / `ports/` / `engine/` / `utils/` are SDK-free; only `adapters/` touches ADK or LiteLLM. Enforced by import-linter. |

No vLLM dependency — `gepa-adk` reaches vLLM via LiteLLM's `hosted_vllm/` provider prefix, same path our harnesses already use. Same chat template server-side issues (apply_chat_template for Gemma 4, video_url for Molmo 2) apply.

## Core API

```python
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from gepa_adk import evolve, run_sync, EvolutionConfig, SimpleCriticOutput

model = LiteLlm(model="ollama_chat/llama3.2:latest")

agent = LlmAgent(
    name="greeter",
    model=model,
    instruction="Greet the user appropriately.",
)

critic = LlmAgent(
    name="critic",
    model=model,
    instruction="Score for formal, Dickens-style greetings. 0.0-1.0.",
    output_schema=SimpleCriticOutput,
)

trainset = [
    {"input": "I am His Majesty, the King."},
    {"input": "I am your mother."},
    {"input": "I am a close friend."},
]

config = EvolutionConfig(
    max_iterations=5,
    patience=1,
    reflection_model="ollama_chat/llama3.2:latest",
)
result = run_sync(evolve(agent, trainset, critic=critic, config=config))
print(f"Score: {result.original_score:.2f} -> {result.final_score:.2f}")
print(result.evolved_components["instruction"])
```

The `EvolutionResult` carries: `original_score`, `final_score`, `improvement`, `total_iterations`, `evolved_components` (dict of `component_name -> new_value`), `StopReason`, and the full per-iteration history.

## Evolution targets (all supported in one package)

1. **Single-agent instructions** — `evolve(agent, trainset, critic=critic, config=config)`
2. **Multi-agent co-evolution** — `evolve_group(agents, ...)` evolves multiple agents simultaneously
3. **Workflows** — `evolve_workflow(workflow, ...)` handles `SequentialAgent`, `LoopAgent`, `ParallelAgent`, and nested composites
4. **Output schemas** — `SchemaConstraints` class evolves Pydantic schema field names, descriptions, and ordering
5. **Generation config** — evolve `temperature`, `top_p`, etc. alongside instructions
6. **Multimodal inputs including video** — trainset examples can carry `{"input": "...", "videos": [path1, path2]}`. Supported formats: MP4, MOV, AVI, WEBM, MKV, under 2GB each (Gemini API limit). Confirmed by [`examples/video_transcription_evolution.py`](https://github.com/Alberto-Codes/gepa-adk/blob/HEAD/examples/video_transcription_evolution.py).

## Multimodal video example — the pattern we'd reuse

From `examples/video_transcription_evolution.py`, the shape that maps 1:1 to our kt's use case:

```python
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from gepa_adk import EvolutionConfig, evolve
from pydantic import BaseModel, Field

class VideoDescription(BaseModel):
    description: str = Field(description="Detailed description of the video content")
    key_moments: list[str] = Field(description="Notable moments or events in the video")

class CriticOutput(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    feedback: str

target = LlmAgent(
    name="video_describer",
    model="gemini-2.5-flash",
    instruction="Describe what happens in the video.",  # <-- this gets evolved
    output_schema=VideoDescription,
)

critic = LlmAgent(
    name="critic",
    model="gemini-2.5-flash",
    instruction="...literary rubric...",  # <-- or our 5-axis rubric
    output_schema=CriticOutput,
)

trainset = [
    {"input": "Describe what happens in this video", "videos": ["sample1.mp4"]},
    {"input": "Describe what happens in this video", "videos": ["sample2.mp4"]},
]

config = EvolutionConfig(max_iterations=2, patience=1, max_concurrent_evals=1)
result = await evolve(target, trainset, critic=critic, config=config, runner=runner)
```

Session persistence via `Runner` + `DatabaseSessionService(db_url="sqlite:///evolution.db")` is optional but recommended — it writes every evolution iteration as a queryable session for post-hoc debugging.

## Critic presets that ship with the package

From `gepa_adk.adapters.scoring.critic_scorer`:

| Preset | Intent |
|---|---|
| `SIMPLE_CRITIC_INSTRUCTION` | 0.0-1.0 score with short rationale |
| `ADVANCED_CRITIC_INSTRUCTION` | Multi-criteria rubric |
| `STRUCTURED_OUTPUT_CRITIC_INSTRUCTION` | Specifically evaluates adherence to a Pydantic schema |
| `ACCURACY_CRITIC_INSTRUCTION` | Factual accuracy vs a reference |
| `RELEVANCE_CRITIC_INSTRUCTION` | Relevance-to-input grading |

Plus `create_critic(preset_name, model=...)` factory that returns a pre-configured critic LlmAgent with one of the above instructions + the appropriate Pydantic schema.

**For the kt**: we don't have to use any preset. We can copy our existing `scripts/run_judge.py` `JUDGE_SCHEMA` and rubric text directly as a custom critic. The critic is just an LlmAgent with an `output_schema`.

## Planned use in the kt: capability-ceiling pass 3

The raw research notes ([raw/gepa-adk-research.md](../../raw/gepa-adk-research.md)) carry a full pre-registered sketch for "pass 3" of the capability-ceiling study. Summary:

**Goal**: determine whether the pass-2 negative result was due to bad prompt choices (explanation 2 from the ceiling findings) or a genuine rubric ceiling (explanation 1).

**Method**:
1. For each target model, create an `LlmAgent` wrapping it via LiteLLM (`hosted_vllm/...` for Molmo 2 + Gemma 4, `vertex_ai/...` for Gemini)
2. Create a shared critic = our existing 5-axis judge rubric as an LlmAgent with a `JudgeScores` Pydantic output schema
3. Sample a **new holdout** of psai chunks (disjoint from the first-pass 20) as the evolution trainset
4. Run `evolve()` per target model, starting from the first-pass generic prompt
5. Evaluate the evolved prompts on the original first-pass 20 tasks via `scripts/run_harness.py` + `scripts/run_judge.py`
6. Compare to first-pass AND ceiling-pass baselines

**Pre-registered hypotheses (G1-G4)**:

- **G1**: at least one model's evolved prompt beats its first-pass baseline by > 0.1 rubric points overall. If false, rubric-ceiling explanation (1) is strongly supported.
- **G2**: Molmo 2 gets the biggest evolution win because its first-pass prompt was furthest from optimal. Expected +0.2 to +0.8.
- **G3**: Gemini 2.5 Pro moves < ±0.1 (near rubric ceiling already).
- **G4**: evolved prompts from different target models have qualitatively different structures. If they converge to one shape, there's a single "rubric-optimal" prompt and per-model framing was always wrong.

**Cost estimate**: ~$10-50 API + pod time for the open models. Cheaper than the first two passes because the trainset is smaller (10-20 holdout chunks) and patience-based early stopping kicks in.

**Holdout design**: must use chunks disjoint from the first-pass 20 to avoid overfitting. Re-run `scripts/regen_psai_chunks.py` with a different random seed against the psai corpus.

## Additional future uses

Once the pass-3 framing is validated, GEPA-ADK opens several follow-ups:

1. **Rubric evolution**: use `SchemaConstraints` to evolve the 5-axis rubric itself against human-labeled ground truth. Produces a rubric V2 that matches human judgment better. The current rubric has a known saturation on `application_recognition` and a conflation issue on `action_accuracy` — both fixable.
2. **Structured-output schema evolution**: the first-pass hand-tuned `VideoAnalysis` Pydantic schema with reasoning-first field ordering based on the [Tam 2024 format-tax literature](../concepts/structured-output-quality.md). GEPA could evolve the schema and find a better ordering empirically.
3. **Co-evolved target + critic**: `evolve_group` lets both the target instruction and the judge rubric evolve simultaneously against a shared external signal (e.g., human preferences or programmatic action-accuracy from the psai events log). This is the most methodologically rigorous version of the study.
4. **Generation config search**: temperature + top_p + max_tokens tuning via config evolution, cheaper than a grid search.
5. **Finetune + GEPA pipeline**: after finetuning Gemma 4 or Molmo 2 on a training corpus, run GEPA on the finetuned checkpoint to recover any remaining prompt-level headroom. Two-stage optimization.

## Open questions before a GEPA + kt integration

1. **vLLM `hosted_vllm/` path for LlmAgent** — does ADK's `LlmAgent(model=LiteLlm(model="hosted_vllm/..."))` work out of the box? The sibling project references gepa-adk so probably yes, but worth verifying before committing pod time.
2. **Critic noise handling** — our judge uses `temperature=0.7` + 3-sample mean. GEPA's default critic runs one sample per candidate. Does evolution stability require wrapping the critic in a multi-sample aggregator?
3. **Vertex AI rate limits during evolution** — at `max_concurrent_evals=4 × max_iterations=10 × trainset=20`, we can hit Gemini 2.5 Pro's RPM limit. Judge first-pass saw ~10% 429 failures at 8 workers — GEPA needs similar backoff handling.
4. **Evolution seed** — start from the first-pass generic prompt (high baseline) or a minimal prompt (low baseline, more room for GEPA to demonstrate value)?
5. **Schema stability** — if we evolve output schemas alongside instructions, the downstream harness + judge scripts need variable-schema handling. Simpler to lock the schema for pass 3 and only evolve the instruction.
6. **Holdout source** — same-distribution psai holdout (cheapest, fastest) vs. cross-dataset holdout (AgentNet or OSWorld, strongest validity signal).

## Connections

- [Raw research notes](../../raw/gepa-adk-research.md) — full extraction with the pass-3 sketch and all open questions
- [GEPA paper (arXiv:2507.19457)](https://arxiv.org/abs/2507.19457) — the underlying algorithm
- [GEPA reference implementation](https://github.com/gepa-ai/gepa) — the upstream `gepa` package that `gepa-adk` is ADK-porting
- [VLM computer-use capability ceiling study](../studies/vlm-computer-use-capability-ceiling.md) — the negative-result study that motivates a GEPA-based pass 3
- [VLM computer-use comparison (first pass)](../studies/vlm-computer-use-comparison.md) — the baseline any evolved prompt would be measured against
- [LLM-as-judge methodology concept](../concepts/llm-as-judge.md) — the 5-axis rubric becomes the GEPA critic's instruction
- [Google ADK entity](google-adk.md) — the runtime GEPA sits on. We had skipped ADK for the first-pass eval framework, but GEPA's ADK-native design brings it back for prompt evolution.
- [LiteLLM entity](litellm.md) — shared transport layer
- [molmo-video-analyzer (sibling project)](molmo-video-analyzer-project.md) — references `gepa-adk` in its tech stack as the "genetic prompt optimization" layer
- [Structured output quality concept](../concepts/structured-output-quality.md) — Tam 2024 format-tax literature that motivates schema evolution
- [Molmo 2 entity](molmo-2.md) — most likely to benefit from evolved prompts per G2
- [Gemma 4 entity](gemma-4.md) — MoE variant (26B A4B) dropped hardest in pass 2, may need GEPA to find a non-confabulating prompt
- [Gemini entity](gemini.md) — the `MEDIA_RESOLUTION_HIGH` video block from pass 2 is orthogonal to GEPA; prompt evolution stays available even with resolution fixed at default
