# Structured output mechanisms across VLM serving surfaces

**Sources**: Vertex AI structured output docs + AI Studio structured output reference + LiteLLM json_mode docs + vLLM structured outputs doc (main branch via raw.githubusercontent), fetched 2026-04-10. Plus general knowledge of `response_format` patterns across providers.

## TL;DR — how to force JSON schema output on each serving surface

| Surface | Mechanism | Schema format | Pydantic support | Video+schema works? |
|---|---|---|:---:|:---:|
| **Vertex AI (Gemini 2.5 / 3.1)** | `response_mime_type="application/json"` + `response_json_schema=...` in config | JSON Schema dict OR Pydantic `.model_json_schema()` | ✓ (via `.model_json_schema()`) | **Not explicitly documented, but expected to work** |
| **LiteLLM** | `response_format={"type": "json_schema", ...}` or Pydantic class directly | JSON Schema or `BaseModel` subclass | ✓ (directly) | Unknown — LiteLLM docs don't mention multimodal |
| **vLLM (OpenAI-compat)** | `response_format={"type": "json_schema", "json_schema": {"name": ..., "schema": ...}}` + `--structured-outputs-config.backend` server flag | `Model.model_json_schema()` or raw dict | ✓ (beta `client.beta.chat.completions.parse()`) | **Not explicitly documented — no VLM-specific notes** |

## Gemini on Vertex AI

**Key parameters**:
- `response_mime_type="application/json"` — tells the model to emit JSON
- `response_json_schema=<schema>` — the schema itself (Python) / `responseJsonSchema` (JS)

**Note on naming**: older docs say `response_schema`; current docs say `response_json_schema`. Both work in practice; `response_json_schema` is the newer/preferred spelling.

**Supported Gemini variants**: 2.5 Flash, 2.5 Pro, 2.5 Flash-Lite, 3.1 Pro, 3.1 Flash-Lite — per the Vertex AI docs page. Available across GA and preview SKUs.

**Python minimal example**:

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
    contents="Extract person info",
    config={
        "response_mime_type": "application/json",
        "response_json_schema": response_schema,
    },
)
```

**Pydantic integration**:
```python
class Recipe(BaseModel):
    recipe_name: str
    ingredients: List[Ingredient]

# Then pass Recipe.model_json_schema() as the schema.
# Validate on the way back: Recipe.model_validate_json(response.text)
```

**Supported JSON Schema features**:
- Required fields (`"required": [...]`)
- Enums (`"enum": [...]`)
- Nested objects (full `object` type with nested `properties`)
- Arrays (`"type": "array"` with `items`)
- Type constraints (`minimum`, `maximum`, `minItems`, `maxItems`)
- Descriptions (`title`, `description`) — these guide model behavior, not just documentation

**Unsupported / limited features**:
- **Patterns** (regex constraints on strings) — not supported
- **`anyOf` / `oneOf`** — limited support; can trigger `InvalidArgument: 400`
- **Overly complex nested structures** — can trigger 400s
- **Pattern constraints** — no
- "The model ignores unsupported properties" — silent, not a hard error

**⚠ Quality caveats from the docs**:
- *"Using structured output on tuned Gemini models can result in decreased model quality."*
- *"Structured output guarantees syntactically correct JSON, it does not guarantee semantic correctness."*
- **The schema counts toward input tokens.** Larger schemas = higher cost and more context usage.

**Video input + schema — NOT explicitly documented**. The Vertex AI examples show text-only schema usage. No worked examples of video content block + `response_json_schema` in the same call. But there's no documented reason it wouldn't work — the `response_mime_type` and `response_json_schema` parameters live on the generation config, and the video content block lives in the request. These are orthogonal. **Expected to work; verify empirically on a smoke test before running the full study.**

**Version differences**:
- **Gemini 3.1 Pro/Flash** add tool support (Google Search, URL Context, Code Execution, File Search, Function Calling) alongside structured outputs — new in the 3.x tier
- **Gemini 2.0** required explicit `propertyOrdering` lists; **2.5+ removed this requirement**

## LiteLLM unified structured output

LiteLLM's `response_format` parameter abstracts the per-provider differences. Three shapes:

```python
# JSON object mode (basic — just "emit JSON, no schema")
response_format={"type": "json_object"}

# JSON schema mode (schema enforcement)
response_format={
    "type": "json_schema",
    "json_schema": {
        "name": "schema_name",
        "schema": {...},
        "strict": True,
    }
}

# Pydantic class direct
from pydantic import BaseModel
class EventsList(BaseModel):
    events: list[str]

response_format=EventsList  # LiteLLM converts to json_schema internally
```

**Full `json_schema` support per LiteLLM's provider matrix**:
- OpenAI + Azure OpenAI
- xAI (Grok-2+)
- **Google AI Studio (Gemini)**
- **Vertex AI (Gemini + Anthropic models on Vertex)**
- Bedrock
- Anthropic API
- Groq
- Ollama
- Databricks

**`hosted_vllm/` support**: **NOT listed** in LiteLLM's supported-providers matrix for `json_schema`. However, LiteLLM's `hosted_vllm/` provider is a thin OpenAI-compat pass-through, so anything vLLM's server accepts natively (`response_format`) LiteLLM forwards unchanged. In practice this should work for vLLM-served models, but it's not officially tested by LiteLLM and may need manual verification.

**Pydantic integration** is clean: pass a `BaseModel` subclass directly as `response_format=MyClass` and LiteLLM converts to JSON Schema internally. Validate on the way back with `MyClass.model_validate_json(response.choices[0].message.content)`.

**Client-side validation fallback**: for models like `gemini-1.5-flash` that don't natively support schema enforcement, set `litellm.enable_json_schema_validation=True` to validate responses against the schema on the client side. Doesn't prevent bad output, but catches it.

**Multimodal + structured output combined**: LiteLLM docs don't mention this explicitly. Since `response_format` is orthogonal to the `messages` content (which is where the video goes), it's expected to work. Verify empirically.

## vLLM structured outputs

**Backends available**:
- **xgrammar** (current default, fast)
- **guidance** (Microsoft's declarative constraint language)
- **outlines** (JSON Schema / regex / EBNF)
- **lm-format-enforcer**

**Server flag** (newer syntax in vLLM main):
```bash
vllm serve <model> \
  --structured-outputs-config.backend xgrammar \
  --structured-outputs-config.enable_in_reasoning true  # needed for Qwen3 Coder reasoning mode
```

Older `--guided-decoding-backend` flag may still work as an alias; check the specific vLLM version.

**OpenAI-compatible API request syntax**:

```python
response_format={
    "type": "json_schema",
    "json_schema": {
        "name": "schema-name",
        "schema": YourModel.model_json_schema()
    }
}
```

**Alternative vLLM-specific structured output knobs** (via `extra_body`):
```python
extra_body={
    "structured_outputs": {"choice": ["A", "B", "C"]}    # multiple choice
    # or: {"regex": "^[a-z]+$"}
    # or: {"grammar": "<EBNF>"}
    # or: {"structural_tag": "<tag>"}
}
```

These live outside the OpenAI-standard `response_format` and are vLLM-specific extensions.

**Pydantic integration**: two approaches documented:

1. Standard: extract schema via `Model.model_json_schema()` and pass to `response_format`
2. **Beta OpenAI client**: use `client.beta.chat.completions.parse()` with Pydantic models directly — cleaner syntax that mirrors OpenAI's official structured output SDK

**Multimodal (VLM) + structured output**:

**No VLM-specific limitations or guidance mentioned in the vLLM docs.** This is an open question for our study. Two plausible scenarios:

1. **Works cleanly** — guided decoding is a decoder-side constraint applied to the output logits. The vision tower runs normally; the schema just shapes the text-token output after the multimodal forward pass. No reason to expect interaction.
2. **Interacts badly** — if the vision tower's tokens leak into the decoder context in a way that guided decoding can't handle (e.g. special tokens that break grammar matching), or if the schema forces the model to ignore visual features in favor of schema compliance.

**We have to test this empirically for Molmo 2 and Gemma 4 specifically before committing the study to structured output via vLLM.** A 5-clip smoke test will tell us.

**Known limitation**: structured outputs might become disabled with Qwen3 Coder reasoning if content doesn't parse into the `reasoning` field separately. Irrelevant for Molmo 2 and Gemma 4 video but worth flagging if we ever extend to a Qwen3 Coder comparison.

## Quality impact — the thing nobody measures

**Universal caveat across all three surfaces**:

- Gemini docs: *"Structured output guarantees syntactically correct JSON, it does not guarantee semantic correctness."*
- Gemini docs: *"Using structured output on tuned Gemini models can result in decreased model quality."*

**What the literature doesn't tell us**:

1. **How much quality drop?** No published benchmark comparing free-form vs JSON-schema-constrained output on the same VLM+task.
2. **Does the drop depend on schema complexity?** Intuition says more fields = more constraint = more drop, but unmeasured.
3. **Does the vision tower degrade, or just the text decoder?** I.e. does forcing a schema make the model "look less carefully" at the video, or just "speak more rigidly about what it saw"?
4. **Is the drop worse for smaller models?** Likely yes (smaller models have less spare capacity to satisfy both schema and content simultaneously) but unmeasured.

**For the study**: this is an empirical question we can answer. Run 5 pilot clips under both free-form and structured output; compare judge scores. If the drop is < 0.2 points on the 1-5 scale, structured output is worth it for the scoring benefits. If > 0.5, revert to free-form.

## Recommended strategy for the VLM comparison study

**One unified schema** (the one from the schemas research agent), prompted via LiteLLM with `response_format` passed to all three provider families. Expected behavior per family:

- **Gemini via Vertex**: native `response_json_schema` enforcement. Highest confidence in schema compliance. Quality caveat: the docs warn about tuned-model degradation.
- **Molmo 2 via vLLM `hosted_vllm/`**: vLLM's xgrammar backend enforces the schema. **Untested for multimodal input.** Smoke-test first.
- **Gemma 4 via vLLM `hosted_vllm/`**: same as Molmo 2. **Untested for multimodal input.** Smoke-test first.

**Backup plan if vLLM multimodal + structured output fails**:

1. Serve the open models without structured output enforcement, emit free-form text
2. Post-process with a second LiteLLM call to a cheap judge (Gemini 2.5 Flash) that extracts the schema from the free-form output
3. Judge quality against the extracted JSON rather than the raw free-form

**This is less clean** (adds a second model in the loop, costs more tokens, potentially introduces new errors) but it's a known-working fallback. Worth documenting as the contingency.

**Smoke test plan** (implicit in the study runbook, explicit here):

1. Pick 5 clips from the psai sample
2. Run each of Molmo 2-8B / Gemma 4-26B A4B / Gemini 2.5 Flash twice: once free-form, once with the unified schema enforced
3. Judge both runs with Gemini 2.5 Pro
4. Compare:
   - Schema compliance rate (free-form can't produce a valid schema, so this is 0 vs 100% or close)
   - Judge score delta between free-form and structured (this is the quality-drop measurement)
   - vLLM specifically: does it accept the request at all, or error out on multimodal + structured output combo
5. Go/no-go decision: structured output adopted if schema compliance is ≥90% and judge score delta is ≤0.3 points

## Sources

- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/control-generated-output (Vertex AI structured output)
- https://ai.google.dev/gemini-api/docs/structured-output (AI Studio structured output reference)
- https://docs.litellm.ai/docs/completion/json_mode (LiteLLM json_mode docs)
- https://raw.githubusercontent.com/vllm-project/vllm/main/docs/features/structured_outputs.md (vLLM docs via raw GitHub)
