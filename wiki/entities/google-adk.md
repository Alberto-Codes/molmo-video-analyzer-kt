---
title: "Google ADK (Agent Development Kit)"
type: entity
tags: [adk, google, agents, orchestration, litellm-wrapper, evaluation-framework, gepa-adk-foundation]
created: 2026-04-10
updated: 2026-04-11
sources: [litellm-adk-integration]
---

# Google ADK (Agent Development Kit)

**Google's open-source agent framework.** Alberto's `../molmo-video-analyzer` project uses ADK for agent pipelines with a LiteLLM wrapper for non-Gemini models. For the first-pass and pass-2 comparison studies, ADK was partially relevant — the LiteLlm wrapper was useful but the built-in evaluation framework is agent-trajectory-centric and not well-suited to side-by-side VLM quality comparison, so we used LiteLLM directly and hand-rolled the harness + judge.

> **Updated 2026-04-11**: ADK became directly relevant via [`gepa-adk`](gepa-adk.md) — Alberto's own package that builds evolutionary prompt optimization on top of ADK's `LlmAgent` primitive. The pass-3 capability-ceiling tiebreaker uses ADK as the target/critic runtime (via gepa-adk's API), not as the evaluation framework. We're still skipping ADK's built-in eval framework, but we're now dependent on ADK's `LlmAgent` + `Runner` + `DatabaseSessionService` primitives for the evolution loop. This revises the earlier "partially relevant" framing to **"relevant through gepa-adk as a foundation, not as a standalone eval tool"**.

**Repo**: https://github.com/google/adk-python
**Docs**: https://adk.dev/

## What ADK provides

- **`LlmAgent` / `Agent`** — agent primitive with instructions, tools, sub-agents
- **Execution loop / Runner** — step-wise agent execution with event streams
- **Session / state management** — conversation state, memory, artifacts
- **Tool system** — function tools, built-in Google tools, MCP tools
- **Multi-agent orchestration** — sequential, parallel, loop agent workflows
- **Evaluation framework** (see § below)
- **Dev UI (`adk web`)** — interactive debugging, single-agent eval UI

## The LiteLlm wrapper

Native model client is `Gemini` via google-genai SDK. For non-Gemini models, ADK ships `google.adk.models.lite_llm.LiteLlm`:

```python
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

molmo_agent = LlmAgent(
    name="molmo_agent",
    model=LiteLlm(
        model="hosted_vllm/allenai/Molmo2-8B",
        api_base="http://localhost:8000/v1",
        api_key="EMPTY",
    ),
    instruction="You analyze computer-use videos.",
)

gemma_agent = LlmAgent(
    name="gemma_agent",
    model=LiteLlm(model="hosted_vllm/google/gemma-4-26B-A4B-it",
                  api_base="http://localhost:8000/v1",
                  api_key="EMPTY"),
    instruction="You analyze computer-use videos.",
)

gemini_agent = LlmAgent(
    name="gemini_agent",
    model="gemini-2.5-pro",  # Native Gemini client, no LiteLLM wrapper
    # OR: model=LiteLlm(model="vertex_ai/gemini-2.5-pro"),
    instruction="You analyze computer-use videos.",
)
```

Same `LlmAgent` class, same tools, same prompts — different backends. Anything you'd pass to `litellm.completion()` forwards via `LiteLlm(**kwargs)`.

## Multimodal / video handling

**ADK has no video decoder.** It passes multimodal `Content` / `Part` objects through to the model client. When the client is `LiteLlm`, ADK translates parts into LiteLLM's content-block dicts.

### ⚠️ Known issue: LiteLLM file_uri passthrough bug

[google/adk-python #4112](https://github.com/google/adk-python/issues/4112): `file_data.file_uri` passthrough is **incomplete** for LiteLLM vision models in some ADK versions. The translation of Vertex-style file-URI Parts into LiteLLM's unified `file` content block is buggy.

**Impact on this study**: if we went the ADK-agent route and sent video URIs to Gemini via the LiteLlm wrapper, the URI might not reach Vertex intact. The workaround is to **bypass `LlmAgent.run()`** for multimodal turns and call `litellm.completion()` directly.

**Translation**: for the video comparison study, the LiteLlm wrapper buys us nothing — we'd immediately have to skip it and call LiteLLM directly. So the ADK layer adds friction without adding value for this specific study.

## Evaluation framework — why we're skipping it

ADK's eval framework is real and well-featured **for agent trajectories**. It's just not the right tool for raw VLM quality comparison.

### What it's good at

- Tool call sequence validation (`tool_trajectory_avg_score`)
- ROUGE-based response matching (`response_match_score`)
- LLM-as-judge scoring (`final_response_match_v2`, `rubric_based_final_response_quality_v1`)
- Hallucination detection (`hallucinations_v1`)
- Multi-turn evaluation (`multi_turn_task_success_v1`, etc.)
- Safety checks via Vertex AI safety SDK
- CLI runner: `adk eval <agent_module> <evalset.json> --config_file_path <eval_config.json>`
- Single-agent Dev UI (`adk web`) with pass/fail surface

### What it's not good at for this study

1. **Agent-centric**: metrics assume tool calls, rubric grading, multi-turn flows — the VLM study is single-shot describe-a-video
2. **No multi-model comparison**: the CLI takes ONE agent module. To compare 3-4 models on the same evalset, run `adk eval` N times and diff outputs manually
3. **No built-in side-by-side table**: the Dev UI shows single-agent results
4. **No CSV export**: results come out as `EvalResult` / `EvalCaseResult` JSON from the Python API
5. **No MLflow / W&B integration**
6. **The LiteLLM file_uri bug** (#4112) directly blocks the multimodal path we need
7. **Additional open issues**:
   - [adk-web #266](https://github.com/google/adk-web/issues/266) — silent frontend failures
   - [adk-python #3868](https://github.com/google/adk-python/issues/3868) — rubric criteria output includes judge prompt instead of score

### The alternative we're using

A ~100-line pandas + LiteLLM harness with a custom judge prompt gives us:
- Direct control over the judge prompt (not schema-constrained)
- Multi-model comparison as a simple nested loop
- Native pandas output (CSV, pivot tables, joins)
- No friction from ADK's LiteLLM translation layer
- Easy to add MLflow / W&B if we want

See the [VLM computer-use study](../studies/vlm-computer-use-comparison.md) for the exact harness design.

## When ADK DOES earn its place

**Keep ADK in scope for the downstream product**, not for this evaluation study. Specifically:

- When the VLMs are wrapped in an **actual tool-using agent** (e.g. "describe what the user did, then generate a clean SOP document")
- When you need **multi-turn conversation state** over a sequence of clips or sessions
- When the comparison becomes "does agent A complete more tasks than agent B" rather than "which VLM describes single clips more accurately"
- When you want the **Dev UI** for interactive debugging of agent behavior
- When you want **tool trajectory validation** — for example, did the agent correctly invoke `ffmpeg` when asked to segment a clip?

The eval framework's trajectory metrics are well-matched to those production use cases. They're just overbuilt for "compare one-shot VLM outputs on the same set of videos".

## Connections

### Related entities
- [LiteLLM](litellm.md) — the transport layer ADK wraps via `google.adk.models.lite_llm.LiteLlm`; the layer we use directly in this study to avoid the file_uri bug
- [Gemini](gemini.md) — ADK's native client target (via `google-genai` SDK, not LiteLLM)
- [Molmo 2](molmo-2.md) — testable through ADK's LiteLlm wrapper in principle, blocked by adk-python #4112 in practice
- [Gemma 4](gemma-4.md) — same as Molmo 2

### Studies
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — the study that decided to skip ADK's eval framework and use a direct LiteLLM harness instead

### Sources
- [litellm-adk-integration raw notes](../../raw/litellm-adk-integration.md) — full ADK eval framework analysis

### External references
- [`../molmo-video-analyzer`](https://github.com/Alberto-Codes/molmo-video-analyzer) — Alberto's downstream project that uses ADK in production for agent orchestration (where ADK earns its place; different use case from this comparison study)

## Open questions

1. **Does the ADK #4112 LiteLLM file_uri bug still exist in the current ADK release**, or was it fixed recently? Worth checking if we ever want to bring ADK back into the eval loop.
2. **Can `adk web` be scripted** to produce a multi-agent comparison page, or is it strictly single-agent? If scriptable, that's a partial mitigation for the "no side-by-side" gap.
3. **Does ADK's `LlmAgent` support streaming responses** from `LiteLlm`-wrapped models? Matters for interactive debugging, not for batch eval.
