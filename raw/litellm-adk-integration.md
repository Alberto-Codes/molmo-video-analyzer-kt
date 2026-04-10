# LiteLLM + Google ADK + ADK eval framework research

**Source**: research subagent, fetched 2026-04-10.

## TL;DR

**Use LiteLLM as the unified transport layer; skip the ADK eval framework for this specific study.** LiteLLM genuinely unifies Vertex Gemini + vLLM-served open models behind one `completion()` call, with documented video passthrough. ADK's eval framework is built for agent-trajectory evaluation, not side-by-side VLM quality comparison — you'd fight it. A ~100-line pandas + LiteLLM harness with a custom judge prompt is the right tool.

## 1. LiteLLM as unified completion() surface

**Yes** — all three families work through `litellm.completion()` with different provider prefixes.

### Gemini via Vertex AI

Model strings: `vertex_ai/gemini-2.5-pro`, `vertex_ai/gemini-2.5-flash`, `vertex_ai/gemini-3-pro` (while it existed), etc.

Auth options (pick one):
- **ADC**: `gcloud auth application-default login`, then set `VERTEXAI_PROJECT` + `VERTEXAI_LOCATION` env vars (or pass `vertex_project=` / `vertex_location=` kwargs)
- **Service account JSON**: `export GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json` + VERTEXAI vars
- **Inline credentials**: load JSON and pass as `vertex_credentials=` kwarg

```python
from litellm import completion

response = completion(
    model="vertex_ai/gemini-2.5-pro",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

**Key note**: LiteLLM's `vertex_ai/` provider is a **native Vertex wrapper** — it does NOT honor the `GOOGLE_GENAI_USE_VERTEXAI=true` env var (that's a google-genai SDK flag). For LiteLLM, the `vertex_ai/` prefix IS the switch. Different mechanism, same destination.

### vLLM-served open models (Molmo 2, Gemma 4)

Model string: `hosted_vllm/<model-name>`, `api_base` pointing at the vLLM OpenAI-compatible server.

```python
import litellm

response = litellm.completion(
    model="hosted_vllm/allenai/Molmo2-8B",
    messages=messages,
    api_base="http://vllm-host:8000/v1",
    api_key="EMPTY",   # or HOSTED_VLLM_API_KEY env var
)
```

Same pattern for Gemma 4 — swap the model suffix. The `hosted_vllm/` prefix is a thin pass-through to the OpenAI-compat endpoint; anything vLLM's server accepts, LiteLLM forwards.

## 2. Video input in LiteLLM

### Vertex AI (Gemini) — documented, works

LiteLLM uses a unified `"type": "file"` content block with `file_id` URIs. Supported schemes: `gs://`, `https://`, `data:video/mp4;base64,...`.

```python
response = completion(
    model="vertex_ai/gemini-2.5-flash",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Analyze this video"},
            {"type": "file", "file": {
                "file_id": "gs://bucket/clip.mp4",
                "format": "video/mp4"
            }},
        ],
    }],
)
```

LiteLLM translates this to Vertex's `fileData` / `inline_data` Part format internally. Equivalent to the native `google-genai` `file_uri` pattern.

### vLLM — documented, with big caveats

vLLM accepts `{"type": "video_url", "video_url": {"url": "..."}}` for models that declare video support in their chat template.

**The Molmo 2 / Gemma 4 problem**: neither model's vLLM registry entry currently declares first-class video support in the chat template (Molmo 2 is `T + I+ / V` meaning text+multi-image OR text+video but not mixed — the video path goes through a different code branch than images). **Videos must be pre-decoded to frames** and sent as a sequence of `image_url` blocks OR via the offline `multi_modal_data={"video": frames}` path.

LiteLLM passes through `image_url` blocks unchanged, so the workaround works:

```python
# Pre-decode video → list of base64 frames or URLs
frame_urls = decode_video_to_frames(video_path)  # your choice: torchcodec or cv2

messages = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe what the user is doing"},
    ] + [
        {"type": "image_url", "image_url": {"url": f}} for f in frame_urls
    ]
}]
```

This means the **decoder choice** (torchcodec vs cv2) happens **in your code before LiteLLM is called**, not inside LiteLLM or inside the vLLM server. You can equalize decoders by pre-decoding with torchcodec and feeding the same frames to all models.

## 3. Google ADK — what it is

**Google's open-source agent framework** (`google/adk-python`, docs at `adk.dev`). Provides:

- **`LlmAgent` / `Agent`** — the agent primitive with instructions, tools, sub-agents
- **Execution loop / Runner** — step-wise agent execution with event streams
- **Session / state management** — conversation state, memory, artifacts
- **Tool system** — function tools, built-in Google tools, MCP tools
- **Multi-agent orchestration** — sequential, parallel, loop agent workflows
- **Evaluation framework** — see section 4
- **Dev UI / `adk web`** — interactive debugging

Native model client is `Gemini` via google-genai SDK. For non-Gemini models, ADK ships a **`LiteLlm` wrapper** at `google.adk.models.lite_llm.LiteLlm`:

```python
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

agent = LlmAgent(
    name="molmo_agent",
    model=LiteLlm(
        model="hosted_vllm/allenai/Molmo2-8B",
        api_base="http://localhost:8000/v1",
        api_key="EMPTY",
    ),
    instruction="You analyze computer-use videos.",
)
```

Swap `model="vertex_ai/gemini-2.5-pro"` for Gemini, `openai/gpt-4o` for OpenAI, etc. **Same agent code, same tools, different backend.**

### Multimodal / video handling in ADK

ADK has **no video decoder** — it passes multimodal `Content` / `Part` objects through to the model client. When the client is `LiteLlm`, ADK translates parts into LiteLLM's content-block dicts.

**⚠️ Known issue**: [google/adk-python #4112](https://github.com/google/adk-python/issues/4112) — `file_data.file_uri` passthrough is **incomplete** for LiteLLM vision models in some ADK versions. The translation of Vertex-style file-URI Parts into LiteLLM's unified `file` content block is buggy. **Workaround**: bypass `LlmAgent.run()` for multimodal turns and call `litellm.completion()` directly.

## 4. ADK evaluation framework deep dive

**What it evaluates**: Both **trajectory** (tool call sequence) and **final response**. Heavily agent-centric but the response-based metrics work for single-shot VLM comparison too.

### File format

JSON files with `.evalset.json` suffix (legacy `.test.json` also supported). Pydantic-validated schema:

```json
{
  "eval_set_id": "vlm_video_bench",
  "name": "VLM video understanding bench",
  "eval_cases": [
    {
      "eval_id": "case_001",
      "conversation": [
        {
          "invocation_id": "inv-001",
          "user_content": {
            "parts": [
              {"text": "Describe what the user does in this clip."},
              {"file_data": {
                "file_uri": "gs://bucket/clip01.mp4",
                "mime_type": "video/mp4"
              }}
            ],
            "role": "user"
          },
          "final_response": {
            "parts": [{"text": "The user opens Chrome, navigates to gmail..."}]
          }
        }
      ]
    }
  ]
}
```

### CLI

```bash
adk eval <agent_module_path> <evalset.json> [--config_file_path <eval_config.json>]
```

Runs the agent against each case and reports pass/fail per metric.

### Built-in metrics (11 total, per `adk.dev/evaluate/criteria/`)

| Metric | Type |
|---|---|
| `tool_trajectory_avg_score` | Exact-match over tool calls (default threshold 1.0) |
| `response_match_score` | ROUGE-1 vs reference (default 0.8) |
| **`final_response_match_v2`** | **LLM-judge semantic match** |
| **`rubric_based_final_response_quality_v1`** | **Custom rubric, LLM-judge** |
| `rubric_based_tool_use_quality_v1` | Custom rubric, LLM-judge |
| `hallucinations_v1` | LLM-judge, ungrounded-claim detector |
| `safety_v1` | Vertex AI safety SDK |
| `per_turn_user_simulator_quality_v1` | Multi-turn |
| `multi_turn_task_success_v1` | Multi-turn |
| `multi_turn_trajectory_quality_v1` | Multi-turn |
| `multi_turn_tool_use_quality_v1` | Multi-turn |

### LLM-as-judge config

```json
{
  "criteria": {
    "final_response_match_v2": 0.7,
    "rubric_based_final_response_quality_v1": 0.7
  },
  "judge_model_options": {
    "judge_model": "gemini-flash-latest",
    "num_samples": 5
  }
}
```

### Multi-model comparison

**Not a first-class feature.** The CLI takes **one** agent module. To compare three models, run `adk eval` three times (one per agent) against the same evalset and diff the outputs manually. The `adk web` UI shows single-agent results; **no built-in side-by-side table**.

### Output

Results surface in the `adk web` UI and as JSON via the Python eval API (`EvalResult` / `EvalCaseResult` from `google.adk.evaluation`). **No native CSV export, no MLflow/W&B integration documented.** Writing a ~30-line harness to collect per-metric scores into a DataFrame is necessary.

### Known issues

- [adk-web #266](https://github.com/google/adk-web/issues/266) — evals silently fail in the frontend when tool trajectory check fails
- [adk-python #3868](https://github.com/google/adk-python/issues/3868) — rubric-based criteria output includes the judge prompt instead of just the score
- [adk-python #4112](https://github.com/google/adk-python/issues/4112) — `file_data.file_uri` not always passed through for LiteLLM vision models (**directly affects us**)

## 5. Practical composition recommendation

**Use LiteLLM — skip ADK eval framework for this study.** Rationale:

1. **LiteLLM unifies transport** across Vertex Gemini + vLLM-served open models. Real value, low cost.
2. **ADK eval framework is agent-trajectory-centric**. Metrics assume tool calls, rubric grading, multi-turn flows. For raw VLM quality comparison:
   - No multi-model diff
   - Known LiteLLM file-URI passthrough bug (#4112)
   - No CSV export
   - No W&B / MLflow integration
3. **A ~100-line pandas + LiteLLM harness** gives you everything ADK would at a fraction of the friction:
   ```python
   import litellm, pandas as pd
   
   MODELS = [
       {"name": "molmo2-8b", "model": "hosted_vllm/allenai/Molmo2-8B", ...},
       {"name": "gemma4-26b", "model": "hosted_vllm/google/gemma-4-26B-A4B-it", ...},
       {"name": "gemini-2.5-flash", "model": "vertex_ai/gemini-2.5-flash"},
       {"name": "gemini-3.1-pro", "model": "vertex_ai/gemini-3-1-pro"},
   ]
   
   results = []
   for clip in clips:
       for model in MODELS:
           resp = litellm.completion(model=model["model"], messages=build_prompt(clip), **model.get("kwargs", {}))
           score = judge_score(resp.choices[0].message.content, clip["reference"])
           results.append({"clip": clip["id"], "model": model["name"], "response": ..., "score": score})
   
   df = pd.DataFrame(results)
   df.to_csv("results.csv")
   df.pivot_table(values="score", index="clip", columns="model").to_csv("pivot.csv")
   ```

4. **Keep ADK in the loop** only if the downstream product wraps these VLMs in an actual tool-using agent — in which case the eval framework earns its place by measuring trajectory quality, not raw VLM accuracy.

### Decoder-backend placement in this stack

- **Gemini (Vertex)**: Google decodes server-side from `gs://` or `https://`. We upload the MP4 once, don't worry about frames.
- **vLLM with native video**: vLLM fetches and decodes via its own pipeline (cv2 by default). Works for Molmo 2 via the `multi_modal_data` path.
- **vLLM with frame pre-decoding workaround**: We decode with torchcodec, send as `image_url` list. This is where the decoder-equalization strategy from the HF-vs-vLLM concept page lives.

**Asymmetry we can't eliminate**: Gemini uses Google's server-side decoder; open models use our client-side decoder. These decoders may produce different frame content on VFR computer-use video. Document this in the study limitations.

### Does this eliminate per-family adapter code?

Partially. LiteLLM unifies **transport** but not **content shape**. You still need a small (~20-line) helper per family:

```python
def build_content(model_family, clip_path, prompt_text):
    if model_family == "gemini_vertex":
        return [
            {"type": "text", "text": prompt_text},
            {"type": "file", "file": {"file_id": upload_to_gcs(clip_path), "format": "video/mp4"}},
        ]
    elif model_family in ("molmo2_vllm", "gemma4_vllm"):
        frames = decode_with_torchcodec(clip_path, num_frames=32)
        return [
            {"type": "text", "text": prompt_text},
            *[{"type": "image_url", "image_url": {"url": frame_to_data_uri(f)}} for f in frames],
        ]
```

~20-line helper, not a heavy adapter. LiteLLM still handles the actual API call in both branches.

## Sources

- https://docs.litellm.ai/docs/providers/vertex
- https://docs.litellm.ai/docs/providers/vllm
- https://docs.litellm.ai/docs/completion/vision
- https://docs.litellm.ai/docs/pass_through/vllm
- https://docs.vllm.ai/en/stable/features/multimodal_inputs/
- https://adk.dev/
- https://adk.dev/agents/models/litellm/
- https://adk.dev/evaluate/
- https://adk.dev/evaluate/criteria/
- https://codelabs.developers.google.com/adk-eval/instructions
- https://github.com/google/adk-python/issues/4112
- https://github.com/google/adk-python/issues/3868
- https://github.com/google/adk-web/issues/266
