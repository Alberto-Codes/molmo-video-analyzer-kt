# gepa-adk — research notes

**Research date**: 2026-04-11
**Sources**: `/var/home/Alberto-Codes/Projects/gepa-adk` (local clone), repo README, `src/gepa_adk/__init__.py`, `examples/video_transcription_evolution.py`, `pyproject.toml`

Alberto's own package (PyPI: `gepa-adk`). Discovered during the post-capability-ceiling ingest pass — the study just concluded that hand-written per-model prompts made things worse, and this is literally a library for doing it by evolution instead.

## What it is

**`gepa-adk` evolves Google ADK agent instructions using a genetic algorithm + Pareto frontier selection + critic-based scoring.** Given an agent with a current instruction, a trainset of inputs, and a critic that scores outputs, it iteratively generates candidate instructions, scores them, and keeps the Pareto-optimal ones across multiple objectives.

**Foundation paper**: [GEPA: Generalized Evolutionary Prompt-programming Architecture](https://arxiv.org/abs/2507.19457) (2025). Reference implementation lives at `github.com/gepa-ai/gepa`. `gepa-adk` is Alberto's ADK-native port.

**Key architectural bets**:

- Hexagonal layout (`src/gepa_adk/{adapters,domain,engine,ports,utils}`) with import-linter enforcement — domain/ports/engine/utils are SDK-free
- Async-first (`evolve`, `evolve_group`, `evolve_workflow` are all coroutines; `run_sync` and `evolve_sync` are wrappers)
- ADK-native — takes real `LlmAgent` / `Runner` / `DatabaseSessionService` objects and persists sessions via ADK's session API
- LiteLLM-compatible — any model LiteLLM supports can be the target or the critic (Ollama, Vertex AI, OpenAI, Anthropic, etc.)
- Critic is itself an LlmAgent with a structured output schema (`SimpleCriticOutput` / `CriticOutput`)

## Package facts

| Field | Value |
|---|---|
| Package | `gepa-adk` on PyPI |
| Version | **2.1.0** as of 2026-04-11 |
| License | Apache 2.0 |
| Author | Alberto-Codes |
| Python | 3.12+ |
| Core deps | `google-adk>=1.20.0`, `litellm>=1.80.13`, `nest-asyncio>=1.6.0`, `structlog>=25.5.0` |
| Install | `pip install gepa-adk` |
| Docs | https://alberto-codes.github.io/gepa-adk/ |
| Source | https://github.com/Alberto-Codes/gepa-adk |
| Referenced from | Sibling [`molmo-video-analyzer`](../wiki/entities/molmo-video-analyzer-project.md) README line 105 as part of the tech stack |

## What it can evolve

From the README and `__init__.py` docstring:

1. **Single-agent instructions** — the classic case. `evolve(agent, trainset, critic=critic, config=config)`.
2. **Multi-agent co-evolution** — `evolve_group(agents, trainset, ...)` evolves multiple agents' instructions simultaneously against a shared critic.
3. **Workflow evolution** — `evolve_workflow(workflow_agent, ...)` for `SequentialAgent`, `LoopAgent`, `ParallelAgent`, and nested workflows.
4. **Output schema evolution** — `SchemaConstraints` lets you evolve the Pydantic output schema of an agent, not just the instruction text. Relevant for structured-output experiments.
5. **Generation config tuning** — evolve `temperature`, `top_p`, `top_k`, etc. alongside instructions.
6. **Multimodal inputs including video** — trainset examples can carry `{"input": "...", "videos": ["/path/to/clip.mp4", ...]}`. Confirmed working in `examples/video_transcription_evolution.py`.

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

The result carries: `original_score`, `final_score`, `improvement`, `total_iterations`, `evolved_components` (dict of component name → new value, typically `{"instruction": "..."}`), `StopReason`, and the full `IterationRecord` history.

## Critic presets (already ship with the package)

From `adapters/scoring/critic_scorer.py`:

- `SIMPLE_CRITIC_INSTRUCTION` — the default "score 0.0-1.0 with reasoning"
- `ADVANCED_CRITIC_INSTRUCTION` — longer, structured rubric
- `STRUCTURED_OUTPUT_CRITIC_INSTRUCTION` — preset for evaluating structured-output adherence
- `ACCURACY_CRITIC_INSTRUCTION` — factual accuracy rubric
- `RELEVANCE_CRITIC_INSTRUCTION` — relevance-to-input rubric
- `create_critic(preset_name, model=...)` — factory that returns a pre-configured critic LlmAgent

We don't have to use these — we can wire our existing 5-axis judge directly as a custom critic with its own `output_schema`.

## EvolutionConfig parameters worth knowing

From `from gepa_adk import EvolutionConfig` and the example:

- `max_iterations` — hard cap on evolution rounds
- `patience` — early-stop after N iterations without improvement
- `reflection_model` — model used to propose mutations (separate from the target and critic models)
- `max_concurrent_evals` — throttle for rate-limited APIs (important for Vertex AI)
- Plus others I haven't extracted: `FrontierType` selector, component selector strategy, trajectory config

## Multimodal video trainset format (from `examples/video_transcription_evolution.py`)

```python
trainset = [
    {
        "input": "Describe what happens in this video in vivid detail",
        "videos": [str(videos_dir / "sample1.mp4")],
    },
    {
        "input": "Provide a rich description of the events in this video",
        "videos": [str(videos_dir / "sample2.mp4")],
    },
]
```

Supported formats: **MP4, MOV, AVI, WEBM, MKV (under 2GB each)** — same as Gemini's constraints. Multiple videos per example is supported for comparison tasks.

The example uses Vertex AI Gemini 2.5 Flash as both the target (video describer) and the critic (Victorian-literary scorer). Sessions are persisted via `DatabaseSessionService` pointing at a SQLite file — useful for debugging evolution runs post hoc.

## Relevance to the kt studies — MAJOR

### The capability-ceiling failure this could have prevented

The just-committed [capability-ceiling study](../wiki/studies/vlm-computer-use-capability-ceiling.md) concluded with every pre-registered hypothesis failing because **our hand-written per-model prompts were worse than the first-pass generic prompt**. Three possible explanations were proposed:

1. Judge-rubric bias (rewards confident speculation over grounded refusal)
2. Prompt-specificity (the prompts we wrote were just bad)
3. Ceiling-vs-cooperation (per-model prompts structurally fight the rubric)

**GEPA directly adjudicates between (1) and (2).** If we evolve prompts against the existing 5-axis judge using `gepa-adk`, the evolution loop will find the prompts that actually maximize judge score — whatever their literary style. If the evolved prompts don't beat the first-pass generic, then explanation (1) is correct (the rubric is the ceiling). If they DO beat it, explanation (2) is correct (our hand-crafted prompts were just bad, and there's still capability-ceiling headroom).

This is the experiment the capability-ceiling study needed but didn't run. **The method was in Alberto's own package the whole time.**

### Concrete sketch of "capability-ceiling pass 3 — GEPA-evolved prompts"

**Goal**: separate the "bad prompts" explanation from the "rubric-ceiling" explanation for why pass 2 failed.

**Setup** (one per target model):

```python
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from gepa_adk import evolve, run_sync, EvolutionConfig
from pydantic import BaseModel, Field

# 1. Target agent — the VLM we want to improve
target = LlmAgent(
    name="molmo2_describer",
    model=LiteLlm(
        model="hosted_vllm/allenai/Molmo2-8B",
        api_base="http://vllm:8000/v1",
        api_key="EMPTY",
    ),
    instruction="<first-pass generic prompt here — the starting point>",
)

# 2. Critic — our existing 5-axis judge rubric as an ADK agent
class JudgeScores(BaseModel):
    application_recognition: int = Field(ge=1, le=5)
    text_reading: int = Field(ge=1, le=5)
    action_accuracy: int = Field(ge=1, le=5)
    task_understanding: int = Field(ge=1, le=5)
    hallucination_absence: int = Field(ge=1, le=5)
    overall: float = Field(ge=1.0, le=5.0)
    rationale: str

critic = LlmAgent(
    name="rubric_judge",
    model=LiteLlm(model="vertex_ai/gemini-2.5-pro"),
    instruction="<copy the 5-axis rubric from scripts/run_judge.py's JUDGE_SCHEMA context verbatim>",
    output_schema=JudgeScores,
)

# 3. Trainset — holdout subset of psai chunks (NOT the first-pass 20)
trainset = [
    {
        "input": "Describe what happens in this video in detail.",
        "videos": ["/workspace/.../chunks/task_holdout_1_chunk0.mp4"],
    },
    # ... 10-20 holdout chunks for evolution
]

# 4. Evolve
config = EvolutionConfig(
    max_iterations=10,
    patience=3,
    reflection_model="vertex_ai/gemini-2.5-pro",  # the mutator
    max_concurrent_evals=4,  # stay under Vertex AI rate limits
)

result = run_sync(evolve(target, trainset, critic=critic, config=config))
print("Evolved instruction:", result.evolved_components["instruction"])
print(f"Score: {result.original_score:.2f} → {result.final_score:.2f}")
```

**Evaluation**: run the evolved prompt through the committed `scripts/run_harness.py` on the same first-pass 20 tasks, then `scripts/run_judge.py`, compare to first-pass and ceiling-pass baselines.

**Pre-registered hypotheses for pass 3**:

- **G1**: at least one model's GEPA-evolved prompt beats its first-pass baseline by > 0.1 rubric points overall. If this fails, the rubric-ceiling explanation (1) is strongly supported and capability-ceiling is fundamentally a judge limit, not a prompt limit.
- **G2**: Molmo 2-8B gets the biggest evolution win because its first-pass prompt was furthest from optimal for its output style. Pre-registered expected delta: +0.2 to +0.8 overall.
- **G3**: Gemini 2.5 Pro moves < ±0.1 because it was already near rubric ceiling. No room to evolve further.
- **G4**: the evolved prompts from different target models differ in style (Molmo 2 gets terse/literal, Gemini Pro gets detailed/speculative). If the evolved prompts converge to roughly the same structure across models, there's a single "rubric-optimal" prompt and the per-model framing was wrong from the start.

**Holdout design** (critical for validity): the pass-3 trainset must be **disjoint from the first-pass 20 tasks**. Re-sample 10-20 new psai tasks via `scripts/regen_psai_chunks.py` with a different random seed. Evolve on the new chunks, test on the original 20. This prevents the evolved prompt from overfitting to the specific chunks it was evolved on.

**Cost estimate**: at ~10 iterations × 10-20 trainset examples × ~48 target calls (for the test phase) × 5 models, plus critic scoring on every candidate → very roughly 500-2000 API calls per model × 5 models = **$10-50** on Vertex AI for the whole evolution + evaluation sweep. Plus RunPod pod time for the open models.

### Additional uses beyond pass 3

- **Evolve the judge's rubric itself.** GEPA can optimize output schemas (`SchemaConstraints`). We could evolve the 5-axis rubric against human-labeled ground truth on a subset of clips, producing a rubric V2 that better matches human judgment.
- **Evolve structured-output schemas for the targets.** The first-pass tried `VideoAnalysis` with hand-tuned field ordering (reasoning-first per the Tam et al 2024 format-tax literature). GEPA could evolve the schema field order + descriptions and find a better one.
- **Co-evolve target + critic.** For the next generation of the comparison study, evolve both the target instruction AND the judge rubric against a held-out human-preference signal. This is `evolve_group` with two agents.
- **Generation config search.** Temperature + top_p + max_tokens sweeps via `evolve` with config evolution enabled. Cheaper than a grid search and handles interactions between parameters.

## Architectural notes for future ingest

From `src/gepa_adk/__init__.py`:

- **Hexagonal layers**: `domain` (pure Python, no SDKs) → `ports` (protocols) → `adapters` (SDK-specific) → `engine` (evolution orchestration) → `utils` (helpers) → `api` (top-level public API)
- **Import linting**: pyproject.toml enforces that `domain`, `ports`, `engine`, and `utils` cannot import from external SDKs. Only `adapters` can touch ADK/LiteLLM.
- **Async-first design**: core engine is `AsyncGEPAEngine`; `run_sync` and `evolve_sync` are thin wrappers using `nest_asyncio` to work inside Jupyter notebooks and synchronous entry points
- **Pareto frontier is first-class**: `FrontierType` enum + `MergeProposer` class handle multi-objective optimization when the critic returns vector scores instead of scalar
- **Trajectory extraction**: `TrajectoryConfig` lets you capture the agent's intermediate reasoning / tool calls / errors for the critic to score, not just the final output
- **Session persistence via ADK**: when you pass a `Runner` with a `DatabaseSessionService`, every evolution iteration becomes a queryable session in the SQLite DB. Makes post-hoc analysis of failed runs tractable.

## Open questions for a real GEPA + kt integration

1. **Rate limits on Vertex AI during evolution.** At max_iterations=10 × max_concurrent_evals=4 × 20 trainset × critic calls per candidate, we could hit Gemini 2.5 Pro's RPM limit. Need to profile against the first-pass judge's 429 backoff data (~10% failure rate at 8 workers).
2. **Critic consistency vs judge consistency.** Our judge uses temperature=0.7 and 3-sample aggregation for mean-variance stability. GEPA's critic likely runs one sample per candidate. Is the evolution loop stable under critic noise, or do we need to wrap the critic in a 3-sample aggregator?
3. **vLLM + ADK integration.** The example uses Vertex AI for both target and critic. For our open-model experiments, the target would be `LiteLlm(model="hosted_vllm/...", api_base="http://pod:8000/v1")`. Does ADK's `LlmAgent` accept that path? The sibling `molmo-video-analyzer` README references it, so probably yes, but worth verifying before committing pod time.
4. **Holdout leakage.** If we use psai for both training and evaluation (different tasks but same distribution), the evolved prompts might overfit to psai-specific UI patterns and not generalize to other computer-use datasets. For a publishable result, the holdout needs to be a different dataset entirely (e.g., evolve on AgentNet, eval on psai).
5. **Evolution initialization.** Do we seed GEPA with the first-pass generic prompt (high baseline, easier to improve) or with an empty/minimal prompt (lower baseline, more room for GEPA to demonstrate value)?
6. **Output schema stability.** If GEPA also evolves the output schema, the downstream harness + judge scripts need to handle variable schemas. Easier to lock the schema and only evolve the instruction text.

## Connections

- [gepa-adk entity page](../wiki/entities/gepa-adk.md) — distilled entity page with the pass-3 sketch
- [VLM computer-use capability ceiling study](../wiki/studies/vlm-computer-use-capability-ceiling.md) — the study whose negative result makes this package relevant
- [LLM-as-judge methodology concept](../wiki/concepts/llm-as-judge.md) — the 5-axis rubric that becomes the GEPA critic
- [Google ADK entity](../wiki/entities/google-adk.md) — the runtime GEPA sits on top of
- [LiteLLM entity](../wiki/entities/litellm.md) — the transport layer both target and critic use
- [molmo-video-analyzer project](../wiki/entities/molmo-video-analyzer-project.md) — sibling project that references gepa-adk in its tech stack
- [Structured output quality concept](../wiki/concepts/structured-output-quality.md) — Tam et al 2024 format-tax literature that motivated schema evolution as a research direction
