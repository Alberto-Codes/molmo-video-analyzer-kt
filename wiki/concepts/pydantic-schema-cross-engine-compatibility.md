---
title: "Pydantic schema cross-engine compatibility"
type: concept
tags: [pydantic, json-schema, xgrammar, outlines, gemini, cross-engine, schema-design]
created: 2026-04-10
updated: 2026-04-10
sources: [structured-output-mechanisms, video-action-schemas-research]
---

# Pydantic schema cross-engine compatibility

**Which Pydantic features produce JSON Schema that works across Gemini `response_json_schema`, vLLM `xgrammar`, and OpenAI `response_format` strict mode — vs features that break one or more engines.** This page is a pragmatic compatibility matrix based on documented features + known engine limitations. Unmarked items are flagged as **untested** and will need the smoke test to verify.

**Scope note**: this page is deliberately short and practical. It's not a full research pass — it's what I know from the documentation we've already ingested plus general JSON Schema tooling knowledge. Pilot the schema on all three engines before the full study to verify.

## Our schema at a glance

The [video-to-action schema](video-to-action-schemas.md) uses these Pydantic features:

```python
class Target(BaseModel):
    kind: Literal["element", "coordinate", "app", "url", "keyboard", "region"]
    label: Optional[str] = None
    coordinate: Optional[List[int]] = None

class Action(BaseModel):
    type: Literal["click", "double_click", ...14 values]
    target: Target
    value: Optional[object] = None  # ⚠️ landmine

class Step(BaseModel):
    id: int
    start: str
    end: str
    description: str
    intent: str
    action: Action
    observed_state: Optional[str] = None
    expected_outcome: Optional[str] = None
```

Plus `List[Step]`, nested `BaseModel`s, and default None on optional fields.

## Feature compatibility matrix

| Pydantic feature | Gemini `response_json_schema` | vLLM `xgrammar` | OpenAI strict mode | Notes |
|---|:---:|:---:|:---:|---|
| `str`, `int`, `float`, `bool` | ✅ | ✅ | ✅ | Basic types, universally supported |
| `Literal[...]` (→ enum) | ✅ | ✅ | ✅ | Well-supported. **Enum size**: Gemini is fine with 14 values; larger enums (>50) untested. |
| Nested `BaseModel` | ✅ | ✅ | ✅ | All engines handle this. Depth limits unclear; 3-4 levels is safe. |
| `List[X]` (→ array) | ✅ | ✅ | ✅ | Universally supported. `minItems`/`maxItems` accepted. |
| `Optional[str]` / `Optional[int]` (→ nullable) | ✅ | ⚠️ | ❌ in strict mode | Gemini accepts. xgrammar generally OK. **OpenAI strict requires all fields in `required` and no optional** — conflicts with our schema. |
| **`Optional[object]`** (the landmine) | ⚠️ **untested** | ⚠️ **untested** | ❌ | Pydantic v2 emits something like `{"anyOf": [{"type": "object"}, {"type": "null"}]}` which Gemini docs call out as "limited support — can trigger InvalidArgument: 400". See mitigation below. |
| `Union[str, int, ...]` / `anyOf` | ⚠️ limited on Gemini | ⚠️ | ❌ in strict | Gemini docs warn about `anyOf`/`oneOf` limitations. Avoid where possible. |
| Discriminated unions (Pydantic `Field(..., discriminator=...)`) | ❓ untested | ❓ untested | ❓ | Produces `oneOf` with discriminator property — not broadly tested. |
| `default` values | ✅ | ✅ | ❌ strict mode requires no defaults | Gemini and xgrammar accept. Strict mode conflict. |
| `Field(..., description="...")` | ✅ (guides model behavior, not just docs) | ⚠️ (xgrammar treats as ignored) | ✅ | Gemini uses descriptions to guide output. xgrammar ignores them. Still worth including. |
| `Field(..., examples=[...])` | ⚠️ untested | ⚠️ untested | ❌ | Not reliably propagated. Put examples in the prompt instead. |
| `Field(pattern=r"...")` (regex) | ❌ **not supported** | ✅ | ✅ | Gemini docs explicitly: "Pattern constraints not supported." |
| `Field(min_length=..., max_length=...)` | ⚠️ untested | ✅ | ✅ | Gemini may ignore. |
| `Field(minimum=..., maximum=...)` | ✅ | ✅ | ✅ | Numeric constraints supported. |
| `tuple` type (Pydantic: `tuple[int, int]`) | ⚠️ | ⚠️ | ⚠️ | Pydantic serializes as `{"type": "array", "prefixItems": [...]}` — **prefixItems is a newer JSON Schema draft feature, not universally supported.** Use `List[int]` with `minItems=2, maxItems=2` instead. |
| Recursive models | ❓ untested | ❓ untested | ❌ | Avoid. Breaks most engines. |
| Custom validators (`@field_validator`) | ❌ not in schema | ❌ | ❌ | Validators run at Python-side parse time, don't affect the emitted JSON Schema. Use them for post-hoc cleanup but don't rely on them for enforcement. |

Legend:
- ✅ Works
- ⚠️ Partial support / known limitations / untested
- ❌ Does not work / explicitly unsupported
- ❓ Unknown, not documented

## Known landmines in our current schema

### 1. `Optional[object]` on `Action.value`

**This is the biggest risk.** Pydantic v2 emits something approximating `{"anyOf": [{"type": "object"}, {"type": "null"}]}` for `Optional[object]`. Gemini's docs explicitly warn about `anyOf`/`oneOf` limitations. xgrammar handles unions in theory but in practice VLM-guided JSON often fails on union types.

**Mitigation options** (in order of preference):

1. **Flatten to per-type fields**. Instead of one `value` field that can be string/dict/null, split into explicit fields:
   ```python
   class Action(BaseModel):
       type: Literal[...]
       target: Target
       value_text: Optional[str] = None        # for type / key / navigate
       value_number: Optional[int] = None      # for scroll amount
       value_direction: Optional[Literal["up", "down", "left", "right"]] = None
       # ... model fills only the relevant one per action type
   ```
   Downside: more fields to document. Upside: every field is a basic type, maximum compatibility.

2. **Make `value` a string** and JSON-encode dict values inside. Model emits `'{"direction": "down", "amount": 8}'` for scrolls. Downside: nested parsing on our side.

3. **Leave it as `Optional[object]`** and test empirically. May work. May 400.

**Recommendation**: go with **option 1** (flatten) for the smoke test. It's the safest path to cross-engine compatibility, and the extra fields are cheap.

### 2. Optional fields in OpenAI strict mode

OpenAI's strict mode requires:
- All fields listed in `required`
- No default values
- No optional fields

**We don't use OpenAI's strict mode** — we go through LiteLLM to Vertex AI (Gemini) and vLLM. OpenAI-strict compatibility is irrelevant for our current plan. If we later want to use OpenAI models, we'd need to either disable strict or remove optional fields.

### 3. `tuple[int, int]` for coordinate

If you declare `coordinate: tuple[int, int]` instead of `List[int]`, Pydantic v2 emits `prefixItems` in the JSON Schema — a newer draft feature not universally supported by `xgrammar` or Gemini.

**Our current schema uses `Optional[List[int]]`** — safe, but length is unbounded. If we want to enforce exactly 2 integers, add `min_items=2, max_items=2` via `Field`:

```python
coordinate: Optional[List[int]] = Field(None, min_items=2, max_items=2)
```

Gemini may ignore this; xgrammar and outlines will respect it.

### 4. Large enums on `Action.type` (14 values)

14 enum values is comfortably within all engine limits. No action needed. If we ever expand the vocabulary past 30-40 values, re-check.

## Recommended schema adjustments for cross-engine safety

**Change 1**: flatten `Action.value` to explicit per-type fields

```python
# BEFORE (landmine)
class Action(BaseModel):
    type: Literal[...]
    target: Target
    value: Optional[object] = None

# AFTER (safe)
class Action(BaseModel):
    type: Literal[...]
    target: Target
    value_text: Optional[str] = Field(None, description="Text typed, URL navigated to, key pressed")
    value_scroll: Optional[ScrollValue] = None  # nested BaseModel with direction + amount

class ScrollValue(BaseModel):
    direction: Literal["up", "down", "left", "right"]
    amount: int
```

**Change 2**: explicit list length for `coordinate`

```python
# BEFORE
coordinate: Optional[List[int]] = None

# AFTER
coordinate: Optional[List[int]] = Field(None, min_items=2, max_items=2, description="[x, y] pixel coordinates")
```

**Change 3**: keep descriptions on every field — Gemini uses them as generation hints, not just documentation. Worth the tokens.

**No changes needed** to nested `BaseModel` structure, `Literal` enums, or optional string fields — all well-supported.

## How to verify compatibility before committing

The fastest way to know whether the Pydantic schema round-trips cleanly through each engine:

```python
from pydantic import BaseModel
from video_analysis_schema import VideoAnalysis

schema_dict = VideoAnalysis.model_json_schema()
print(schema_dict)
```

Inspect the output. Red flags:
- `anyOf` with more than 2 entries
- `prefixItems` (newer JSON Schema draft)
- `patternProperties` or `additionalProperties` on a property
- Recursive `$ref` references
- `not` constraints

Then try the schema against each engine in a minimal smoke test (5-line script per engine) before running the full study. If any engine rejects with `InvalidArgument: 400` or xgrammar grammar errors, iterate on the schema.

## Connections

### Concepts
- [Structured output for VLM video](structured-output-for-vlm-video.md) — the mechanics side; this page is the schema-design side
- [Video-to-action schemas](video-to-action-schemas.md) — the schema shape this page analyzes for compatibility
- [Structured output quality](structured-output-quality.md) — the empirical quality question; orthogonal to cross-engine compatibility

### Studies
- [VLM computer-use comparison](../studies/vlm-computer-use-comparison.md) — the study that will empirically verify the compatibility assumptions

## Open questions

1. **Does `Optional[object]` actually break Gemini 2.5 Pro / 3.1 Pro** with video input? Docs warn about `anyOf` limitations but don't quantify. **Needs smoke test.**
2. **Does xgrammar on vLLM handle nested `BaseModel` with `Optional[str]` fields** cleanly for Molmo 2 and Gemma 4? **Needs smoke test — this is part of the same multimodal+schema question.**
3. **What's the maximum enum size** that Gemini and xgrammar handle reliably? Our 14-value vocabulary is comfortable, but useful to know the ceiling.
4. **Does Pydantic v2's `.model_json_schema()` output differ** between Pydantic v2.0 and v2.9? Older versions emit slightly different JSON Schema (e.g. differences in how `Optional` is represented). Use latest Pydantic.
5. **Can we use `StrictStr` / `StrictInt` for additional runtime safety** without breaking JSON Schema output? Probably yes, but unverified.
