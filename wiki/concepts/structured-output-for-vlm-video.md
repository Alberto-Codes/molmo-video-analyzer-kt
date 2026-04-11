---
title: "Structured output for VLM video inference"
type: concept
tags: [structured-output, json-schema, vertex-ai, vllm, litellm, multimodal, guided-decoding]
created: 2026-04-10
updated: 2026-04-10
first_pass_tested: 2026-04-10 (descoped)
sources: [structured-output-mechanisms]
---

# Structured output for VLM video inference

**How to force Molmo 2, Gemma 4, and Gemini to emit the same JSON schema for the same video input.** Grounds the [VLM computer-use study](../studies/vlm-computer-use-comparison.md)'s evaluation-via-structured-output strategy in the actual API surfaces of each serving path.

> **First-pass empirical finding (2026-04-10)**: structured output on Molmo 2-8B via xgrammar **works mechanically but produces materially worse output quality than free-form.** A direct spot check on one psai chunk (task 1 chunk 0, a 60-second OBS + Microsoft Word editing workflow) showed:
>
> - **Free-form**: Molmo 2 correctly named OBS Studio + Microsoft Word, quoted "The Future of Technology", "Calibri", "Key Focus Areas". Detailed, grounded description.
> - **Structured (xgrammar + VideoAnalysis schema)**: Molmo 2 **misidentified the app as "Open Interpreter"** (not in the video at all), produced only 2 steps instead of enumerating the workflow, and used an invalid timestamp format (`">23"`, `">0"`, `">1"` instead of `MM:SS` as the schema specified).
>
> **Implication**: format tax on Molmo 2 is severe enough that structured output may drop the model from "usable" to "unusable" on non-trivial video prompts. The [structured output quality concept](structured-output-quality.md) predicted 5-15pp degradation on reasoning axes for open VLMs from the text-LLM literature; we observed something much larger on video.
>
> **The first pass descoped the 2×2×3 smoke test and ran the main harness free-form** for all 5 models, mirroring the sibling `molmo-video-analyzer` project's production choice (prompt-level schema injection, not xgrammar enforcement). **Follow-up research opportunity**: run a proper controlled A/B on all 5 models × a subset of chunks to produce the first published free-form vs structured delta on VLM video. Neither the text-LLM literature nor the VLM image literature has this data point; a targeted study could publish.
>
> Also discovered during the spot check: **LiteLLM's `vertex_ai/` provider silently drops video content** — sending `video_url` (even as base64) to a Gemini target returns a completion with `prompt_tokens: 17` and no video processed. Documented on the [LiteLLM entity page](../entities/litellm.md). Gemini target runs must use `google-genai` direct.

## TL;DR

Schema enforcement works natively on all three surfaces, but the quality and multimodal compatibility story is uneven:

| Surface | Mechanism | Multimodal+schema documented? | Pydantic support |
|---|---|:---:|:---:|
| **Gemini on Vertex AI** | `response_mime_type="application/json"` + `response_json_schema=...` in config | **No explicit examples**, expected to work | ✓ via `.model_json_schema()` |
| **LiteLLM** unified | `response_format={"type": "json_schema", ...}` or Pydantic class directly | **No notes**, orthogonal to messages | ✓ directly |
| **vLLM `hosted_vllm/`** | `--structured-outputs-config.backend xgrammar` + `response_format` | **No VLM-specific guidance**, decoder-side constraint | ✓ via beta client |

**Critical unknown**: **nobody publishes quality comparisons of free-form vs schema-constrained output on VLMs, let alone on video-VLMs specifically.** Gemini docs explicitly warn *"Using structured output on tuned Gemini models can result in decreased model quality"* — quantified as "a decrease" with no magnitude. The study needs to measure this empirically in a 5-clip smoke test before committing.

## Gemini on Vertex AI

### Mechanism

Two parameters on the generation config:

- **`response_mime_type="application/json"`** — tells the model to emit JSON (not free-form text)
- **`response_json_schema=<schema>`** — the schema itself

Naming note: older docs say `response_schema`; current docs say `response_json_schema`. Both still work; the newer spelling is preferred.

### Supported variants

**All current Gemini models support it**: 2.5 Flash, 2.5 Pro, 2.5 Flash-Lite, 3.1 Pro, 3.1 Flash-Lite. Per the Vertex AI structured output docs.

### Python example (text input, documented)

```python
from google import genai
from google.genai.types import HttpOptions

client = genai.Client(http_options=HttpOptions(api_version="v1"))

response_schema = {
    "type": "OBJECT",
    "properties": {
        "name": {"type": "STRING"},
        "age": {"type": "INTEGER"}
    },
    "required": ["name"]
}

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Extract person info from: 'Alice is 30 years old'",
    config={
        "response_mime_type": "application/json",
        "response_json_schema": response_schema,
    },
)
```

### Video input + schema — **NOT explicitly documented**

The Vertex AI docs show no worked example of `Part.from_uri(file_uri="gs://...", mime_type="video/mp4")` combined with `response_json_schema`. But the parameters are orthogonal (`response_format` on the config, video on the request contents), so it's **expected to work**. **Verify empirically** with a smoke test before the full study.

### Pydantic integration

```python
from pydantic import BaseModel
from typing import List

class Step(BaseModel):
    id: int
    start: str
    end: str
    description: str
    intent: str

class VideoAnalysis(BaseModel):
    video_id: str
    overall_goal: str
    steps: List[Step]

# Pass Pydantic's .model_json_schema() as the schema
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[...],  # video Part + text
    config={
        "response_mime_type": "application/json",
        "response_json_schema": VideoAnalysis.model_json_schema(),
    },
)

# Validate on the way back
result = VideoAnalysis.model_validate_json(response.text)
```

### Supported JSON Schema features

- `required` fields
- `enum` (string literals only)
- Nested `object` with nested `properties`
- `array` with `items` schema
- Numeric constraints: `minimum`, `maximum`, `minItems`, `maxItems`
- **`title` and `description` fields guide model behavior** — not just documentation

### Unsupported / limited features

- **`pattern`** (regex on strings) — not supported
- **`anyOf` / `oneOf`** — limited support, can trigger `InvalidArgument: 400`
- **Overly complex nesting** — can trigger 400s
- **"The model ignores unsupported properties"** — silent, not a hard error

### ⚠ Quality caveats from the Gemini docs

1. *"Using structured output on tuned Gemini models can result in decreased model quality."* — direct quote, no magnitude given
2. *"Structured output guarantees syntactically correct JSON, it does not guarantee semantic correctness."* — this is a pure syntactic guarantee; content accuracy is unchanged
3. **The schema counts toward input tokens.** Larger schemas = higher cost and less room for content
4. **Version differences**: Gemini 2.0 required explicit `propertyOrdering` lists; 2.5+ removed this requirement. Gemini 3.x adds tool support alongside structured outputs that 2.5 doesn't have.

## vLLM (Molmo 2 + Gemma 4 path)

### Backends available

- **`xgrammar`** — current default, fast
- **`guidance`** — Microsoft's declarative constraint language
- **`outlines`** — JSON Schema / regex / EBNF
- **`lm-format-enforcer`**

### Server startup

```bash
vllm serve allenai/Molmo2-8B \
  --structured-outputs-config.backend xgrammar \
  --limit-mm-per-prompt '{"video": 1}' \
  --trust-remote-code
```

Older alias `--guided-decoding-backend` may still work; check the specific vLLM version.

### OpenAI-compatible request

Standard `response_format`:

```python
response_format={
    "type": "json_schema",
    "json_schema": {
        "name": "video_analysis",
        "schema": VideoAnalysis.model_json_schema()
    }
}
```

### vLLM-specific extensions (via `extra_body`)

For non-JSON constraints:

```python
extra_body={
    "structured_outputs": {"choice": ["A", "B", "C"]}   # multiple choice
    # or: {"regex": "^[a-z]+$"}
    # or: {"grammar": "<EBNF>"}
    # or: {"structural_tag": "<tag>"}
}
```

### Pydantic integration

Two approaches:

1. **Standard**: `response_format={"type": "json_schema", "json_schema": {"name": "X", "schema": Model.model_json_schema()}}`
2. **Beta OpenAI client**: `client.beta.chat.completions.parse(..., response_format=MyPydanticClass)` — cleaner syntax that mirrors OpenAI's official structured output SDK

### ⚠ Multimodal (VLM) + structured output is NOT documented

**This is the single biggest open question for the study.** vLLM's structured output docs have **no VLM-specific guidance and no warnings**. Two plausible scenarios:

1. **Works cleanly**: guided decoding is a decoder-side logit constraint. The vision tower runs normally; the schema just shapes the text-token output after the multimodal forward pass. No interaction expected.
2. **Interacts badly**: special tokens from the vision tower break grammar matching, or schema compliance pressures the model to ignore visual features in favor of output format.

**We must test this empirically for Molmo 2 and Gemma 4 specifically** before committing the study. A 5-clip pilot tells us.

### Known limitation

Structured outputs might become disabled with Qwen3 Coder reasoning if content doesn't parse into the `reasoning` field separately. Not directly relevant to Molmo 2 / Gemma 4 video, but worth knowing if we extend the comparison to any Qwen3-thinking model.

## LiteLLM unified structured output

### Three shapes for `response_format`

```python
# 1. JSON object mode (basic — just "emit JSON, no schema")
response_format={"type": "json_object"}

# 2. JSON schema mode (schema enforcement)
response_format={
    "type": "json_schema",
    "json_schema": {
        "name": "schema_name",
        "schema": {...},
        "strict": True,
    }
}

# 3. Pydantic class directly — LiteLLM converts to json_schema internally
from pydantic import BaseModel
class VideoAnalysis(BaseModel):
    ...
response_format=VideoAnalysis
```

### Provider matrix

**Full `json_schema` support per LiteLLM's docs**:
- OpenAI + Azure OpenAI
- xAI (Grok-2+)
- Google AI Studio (Gemini)
- **Vertex AI (Gemini + Anthropic on Vertex)**
- Bedrock
- Anthropic API
- Groq
- Ollama
- Databricks

**`hosted_vllm/` — NOT listed** in LiteLLM's supported-providers matrix for `json_schema`. However, `hosted_vllm/` is a thin OpenAI-compat pass-through: anything vLLM's server accepts natively (`response_format`), LiteLLM forwards unchanged. **Expected to work; untested by LiteLLM officially.**

### Client-side validation fallback

For models that don't natively support schema enforcement:

```python
import litellm
litellm.enable_json_schema_validation = True
```

Validates responses against the schema on the client side. Doesn't *prevent* bad output, but catches it and can retry.

### Multimodal + structured output

**No LiteLLM docs notes on this.** `response_format` is orthogonal to the `messages` content (where the video goes), so expected to work. **Verify empirically.**

### Canonical Python example

```python
from litellm import completion
from pydantic import BaseModel
from typing import List

class Step(BaseModel):
    id: int
    start: str
    end: str
    description: str

class VideoAnalysis(BaseModel):
    video_id: str
    overall_goal: str
    steps: List[Step]

# Vertex AI Gemini with video input + schema
resp = completion(
    model="vertex_ai/gemini-2.5-flash",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe what the user does in this video as a structured step list."},
            {"type": "file", "file": {"file_id": "gs://bucket/clip.mp4", "format": "video/mp4"}},
        ],
    }],
    response_format=VideoAnalysis,
)

result = VideoAnalysis.model_validate_json(resp.choices[0].message.content)
```

Same call shape for `hosted_vllm/allenai/Molmo2-8B` (swap the model string, add `api_base` + `api_key="EMPTY"`). Whether it actually produces schema-compliant output is the empirical question.

## Quality impact — what nobody measures

**Universal caveat across all three surfaces**:

- Gemini docs: *"Structured output guarantees syntactically correct JSON, it does not guarantee semantic correctness."*
- Gemini docs: *"Using structured output on tuned Gemini models can result in decreased model quality."*

**What the literature doesn't tell us**:

1. **How much quality drop?** No published benchmark comparing free-form vs JSON-schema-constrained output on the same VLM+task.
2. **Does the drop depend on schema complexity?** Intuition says yes (more fields = more constraint) but unmeasured.
3. **Does the vision tower degrade**, or just the text decoder? Does forcing a schema make the model "look less carefully" at the video, or just "speak more rigidly about what it saw"?
4. **Is the drop worse for smaller models?** Likely yes (less spare capacity to satisfy both schema and content simultaneously) but unmeasured.

**The study's smoke test answers question 1 for our specific schema + models + videos.** The others remain open for future work.

## Recommended strategy for the study

**Primary path**: one unified schema (see [Video-to-action schemas concept](video-to-action-schemas.md)), prompted via LiteLLM with `response_format=VideoAnalysis` passed to all three provider families.

**Per-family expected behavior**:

- **Gemini via Vertex**: native `response_json_schema` enforcement. Highest confidence in schema compliance. Quality caveat per Gemini docs warning.
- **Molmo 2 via vLLM `hosted_vllm/`**: vLLM's xgrammar backend enforces the schema. **Untested for multimodal input.** Smoke test.
- **Gemma 4 via vLLM `hosted_vllm/`**: same as Molmo 2. **Untested for multimodal input.** Smoke test.

### Backup plan if vLLM + schema + video fails

Three options in order of preference:

1. **Serve the open models without structured output**, emit free-form text, then post-process with a second LiteLLM call to a cheap extractor model (Gemini 2.5 Flash) that converts the free-form output to the schema. Less clean (adds a second model, costs more tokens) but known-working.
2. **Use a different vLLM backend** (try `outlines` or `guidance` instead of `xgrammar`) — might have better multimodal handling
3. **Drop structured output for open models, keep it for Gemini** — accept the asymmetric comparison and note the limitation in the study's methodology section

### Smoke test plan (pre-flight before the full study)

1. Pick 5 clips from the psai sample
2. Run each of Molmo 2-8B / Gemma 4-26B A4B / Gemini 2.5 Flash **twice**: once free-form, once with the unified schema enforced via `response_format`
3. Judge both runs with Gemini 2.5 Pro using the primary study's judge protocol
4. Measure:
   - **Schema compliance rate**: free-form produces 0% valid schema; structured should produce ≥95% valid. If < 95% on any model, investigate.
   - **Judge score delta**: mean score free-form vs structured per model and per axis
   - **vLLM server behavior**: does it accept the request at all, or error out on multimodal + schema combo?
5. **Go/no-go decision**: structured output adopted if:
   - Schema compliance ≥ 95% on all three models
   - Judge score delta ≤ 0.3 points on the 1-5 scale

6. If structured output is not adopted, fall back to free-form with optional post-hoc extraction

## Connections

### Sources
- [Structured output mechanisms raw notes](../../raw/structured-output-mechanisms.md) — full extraction with all provider-specific details

### Concepts
- [Video-to-action schemas](video-to-action-schemas.md) — the unified schema shape we'd use inside `response_format`
- [LLM-as-judge methodology](llm-as-judge.md) — the judge protocol that scores both free-form and structured outputs in the smoke test
- [HF transformers vs vLLM for video](hf-vs-vllm-for-video.md) — where the multimodal + schema compatibility question is most load-bearing

### Studies
- [VLM computer-use comparison study](../studies/vlm-computer-use-comparison.md) — uses this concept page to justify the smoke-test-first approach to structured output

## Open questions

1. **Does vLLM's structured outputs work correctly on Molmo 2 video input?** Untested. Pilot required.
2. **Does vLLM's structured outputs work correctly on Gemma 4 video input?** Untested. Pilot required.
3. **What's the quality delta between free-form and structured on each model?** Unmeasured. Pilot required.
4. **Does Gemini's `response_json_schema` work with video input via LiteLLM's `file` content block?** Expected yes, but not documented. Pilot required.
5. **Does `xgrammar` or `outlines` handle multimodal better on vLLM?** Unknown. Second-order investigation if the xgrammar default fails.
6. **Is there a published quality comparison anywhere** of free-form vs schema-constrained output on VLMs specifically? If so, surface it. If not, this study's pilot data could be the first such comparison in the kt ecosystem.
