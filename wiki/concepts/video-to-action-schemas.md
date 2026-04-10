---
title: "Video-to-action schemas for VLM output"
type: concept
tags: [schema, structured-output, action-extraction, playwright, mind2web, sop, transcript]
created: 2026-04-10
updated: 2026-04-10
sources: [video-action-schemas-research]
---

# Video-to-action schemas for VLM output

**A minimal unified JSON schema for what a VLM should emit about a computer-use video.** Designed to be the intersection of Mind2Web's action vocabulary, Playwright-MCP's element-by-label grounding, Gemini's native timestamp format, VideoGUI's hierarchical decomposition, and the Whisper/VTT transcript shape. **One record type, three downstream consumers** (Playwright pseudo-code, NL transcript, SOP generator) each filtering the fields they care about.

## Design constraints

The schema must:
1. **Be emittable by all three VLM families** (Molmo 2, Gemma 4, Gemini) via `response_format` with a one-shot example
2. **Simplify programmatic scoring** for the study (flat enough that an LLM judge can extract the right fields without parsing nested structures)
3. **Be compatible with downstream Playwright pseudo-code / NL transcript / SOP generation pipelines** without coupling the study to any specific one
4. **Not reinvent anything** that's already standardized — inherit field names and conventions from the canonical schemas where possible
5. **Be learnable in context** — models get one worked example in the prompt, not a schema library to study

## Survey summary — what the existing schemas look like

### Action / trajectory schemas

Twelve schemas surveyed. They converge on `{action_type, target, value}` where `target` is either a coordinate, element index/ref/bid, or DOM/a11y selector.

| Schema | Action vocab | Target format | Has timestamps? |
|---|---|---|:---:|
| **Mind2Web** | `CLICK / TYPE / SELECT` | `backend_node_id` + `tag` + `attributes` (DOM) | ✗ |
| **Browser-Use** | `open / click / type / screenshot / close / state` | Index-based (numbered overlay) | ✗ |
| **BrowserGym** | `click / fill / press / scroll / select_option` + raw Playwright escape | `bid` (a11y backend ID) | ✗ |
| **Playwright-MCP** | `browser_click / type / navigate / hover / snapshot / ...` | `(element, ref)` two-field pattern | ✗ |
| **Claude Computer Use** | 17 actions (`left_click`, `scroll`, `type`, `key`, `drag`, `wait`, ...) | `coordinate: [x, y]` pixel | ✗ |
| **WebArena** | 12 verbs (`click`, `type`, `hover`, `press`, `scroll`, `goto`, ...) | a11y tree `[id]` | ✗ |
| **pyautogui** | `click / doubleClick / moveTo / dragTo / write / press / hotkey / scroll` | Pixel `(x, y)` | ✗ |
| **SeeClick** | (prompt-specified) | Normalized `(x, y) ∈ [0, 1]` | ✗ |
| **AITW** | 7 action types | `touch_point` + `lift_point` normalized coords | ✗ |

**None of the trajectory schemas have native timestamps.** They assume step-wise evaluation against static screenshots or live environments, not video. This is a gap the unified schema fills.

### Transcript / timestamp schemas

| Schema | Format | Common fields |
|---|---|---|
| **WebVTT / SRT** | Text | `start`, `end`, `text` |
| **Whisper JSON** | JSON | `segments[{id, start, end, text, avg_logprob, ...}]` |
| **Gemini native** | Inline tokens | `MM:SS` or `H:MM:SS.sss` strings embedded in text |
| **ARGUS** | JSON | `[{sentence, type (SUM/VD/DA), verdict (EN/CON/UD)}]` — timestamp implicit via ordering |

**Greatest common denominator**: `[{start, end, text}]`. Gemini's string-format timestamps are natively emitted and Whisper/VTT round-trip cleanly, so we use string-format in the unified schema.

### SOP / procedure schemas

| Schema | Structure | Suitable as VLM output? |
|---|---|:---:|
| **BPMN** | Graph of events/activities/gateways, XML | Too heavyweight |
| **Step Functions / Logic Apps / Google Workflows** | JSON with `steps:[{id, action, params, next, on_error}]` | Execution engine, not documentation |
| **LangGraph / CrewAI** | State schemas + nodes/edges / Task+Agent classes | No timestamps, not video-oriented |
| **OpenAI function-calling** | JSON Schema of tools | Tool interface, not workflow |
| **Commercial video-to-SOP tools** | `{step_number, title, instruction, screenshot_ts, annotations}` | Closest match but no open schema |
| **VideoGUI** | Hierarchical high-level / mid-level / atomic | **Best academic precedent** |

**Pattern**: ordered list of steps, each with `intent`, `instruction`, optional `precondition`/`expected_outcome`, optional `action_ref`.

## Common fields across all three output types

Fields that recur in ≥3 of the surveyed schemas:

| Field | Where | Purpose |
|---|---|---|
| `start` / `end` or `timestamp` | WebVTT, Whisper, Gemini, VideoGUI | temporal grounding |
| `action_type` / `op` / `action` | Mind2Web, BrowserGym, WebArena, Computer Use, AITW | verb |
| `target` (element / ref / coord) | all action schemas | what is acted on |
| `value` / `text` | Mind2Web, Computer Use, WebArena, Browser-Use | payload |
| `description` / `narration` / `text` | VideoGUI, Whisper, ARGUS | NL explanation |
| `id` / `step_id` | Whisper, BPMN, Step Functions, VideoGUI | ordering / reference |
| `intent` / `goal` | CrewAI, VideoGUI, SOP tools | why |
| `screenshot` / `frame_ref` | Computer Use, VideoGUI, SOP tools | visual anchor |

**Minimum useful set covering 80% of downstream consumer needs**: `id`, `start`, `end`, `description`, `action_type`, `target`, `value`, `intent`. **Eight fields.**

## The proposed schema

```json
{
  "video_id": "user_privacy_policy_demo_001",
  "video_duration": "00:42",
  "overall_goal": "Find the privacy policy on example.com",
  "environment": {
    "os": "macOS",
    "app": "Chrome",
    "resolution": [1440, 900]
  },
  "steps": [
    {
      "id": 1,
      "start": "00:00",
      "end": "00:03",
      "description": "User opens Google Chrome from the dock.",
      "intent": "Launch a browser to begin web navigation",
      "action": {
        "type": "launch_app",
        "target": {
          "kind": "app",
          "label": "Google Chrome"
        },
        "value": null
      },
      "observed_state": "Empty desktop; Chrome icon visible in dock",
      "expected_outcome": "Chrome window appears with default new tab"
    },
    {
      "id": 2,
      "start": "00:03",
      "end": "00:07",
      "description": "User clicks the address bar and types 'example.com privacy policy'.",
      "intent": "Search for the privacy policy page",
      "action": {
        "type": "type",
        "target": {
          "kind": "element",
          "label": "address bar",
          "coordinate": [720, 75]
        },
        "value": "example.com privacy policy"
      },
      "observed_state": "Chrome new-tab page is active",
      "expected_outcome": "Search suggestions appear in omnibox"
    }
  ]
}
```

## Field specification

### Top-level (5 fields)

| Field | Type | Notes |
|---|---|---|
| `video_id` | string | Opaque identifier, matches the dataset's clip ID |
| `video_duration` | string | `MM:SS` or `H:MM:SS.sss` format (Gemini-native) |
| `overall_goal` | string | What the user was trying to accomplish across all steps. VideoGUI "high-level planning". |
| `environment` | object | `{os, app, resolution: [w, h]}` — context for downstream Playwright synthesis |
| `steps` | array of step objects | See below |

### Per step (10 fields)

| Field | Type | Notes |
|---|---|---|
| `id` | integer | 1-indexed ordering |
| `start` | string | `MM:SS` or `H:MM:SS.sss` start of this step |
| `end` | string | Same format, end of this step |
| `description` | string | 1-2 sentence NL description. Matches ARGUS "sentence" and VideoGUI "mid-level narration". |
| `intent` | string | Why the user took this step. VideoGUI-style goal decomposition. |
| `action` | object | `{type, target, value}` — see below |
| `observed_state` | string | What the UI looked like before the action. Serves as **precondition** for SOP synthesis. |
| `expected_outcome` | string | What should happen after the action. Serves as **postcondition** for SOP synthesis. |

### `action.type` — controlled vocabulary (14 verbs)

```
click | double_click | right_click | type | key | scroll |
drag | hover | navigate | launch_app | wait | read | verify | other
```

**Covers**:
- **Web** (click / type / key / scroll / hover / navigate)
- **Desktop** (all web verbs + launch_app + drag)
- **Mobile** (click / type / scroll / drag / key)
- **Non-action time** (wait / read / verify — the user is looking at something, not interacting)
- **Escape hatch** (other — for when the vocabulary doesn't fit)

**Superset of Mind2Web + WebArena's core, subset of Computer Use's 17 actions.** Chosen to be learnable in a one-shot example.

### `action.target` — how the action is grounded

```json
{
  "kind": "element | coordinate | app | url | keyboard | region",
  "label": "human-readable description (Playwright-MCP-style)",
  "coordinate": [x, y]  // optional, pixel coordinates
}
```

**At least one of `label` or `coordinate` must be present.** Both is better. The `label` + `coordinate` pair lets downstream consumers pick based on their resolver:

- **Playwright synthesizer** uses `label` → `getByText()` / `getByRole()` / `getByLabel()`
- **pyautogui synthesizer** uses `coordinate` directly
- **SOP generator** uses `label` for human readability
- **NL transcript** ignores both; uses only `description`

### `action.value`

- For `type`: the string that was typed
- For `key`: the key or key combo (`Enter`, `Cmd+C`, etc.)
- For `scroll`: `{direction: "up|down|left|right", amount: int}`
- For `navigate`: the destination URL
- For `launch_app`: null (app name is in `target.label`)
- For `click`, `hover`, etc.: null

## Compatibility with downstream pipelines

### Playwright pseudo-code synthesizer

**Needs**: action verb, element descriptor, value.

**Covered**: `action.type`, `action.target.label` (or `coordinate`), `action.value`.

**Gap**: no CSS / XPath selector. Downstream synthesizer resolves `label` → selector via DOM snapshot or Playwright's `getByText` / `getByRole`. **Intentional** — VLMs can't reliably emit selectors without DOM access, and Playwright-MCP uses the same label-based resolution pattern.

### NL transcript index (search / audit / playback)

**Needs**: sentences with timestamps.

**Covered**: `steps[].description` + `start` / `end`. Flatten to `[{start, end, text: description}]` and feed to any VTT / Whisper-shaped consumer.

**Gap**: no speaker label. For silent computer-use video this is fine; add `speaker` field only if narrated.

### SOP / agent builder

**Needs**: ordered steps, intents, preconditions, error paths.

**Covered**: `id`, `intent`, `observed_state` (= precondition), `expected_outcome` (= postcondition).

**Gap**: no explicit error branches. This schema **assumes linear recordings**. Videos with conditional branches need an enrichment layer that adds `on_error` or `branches[]` per step. That enrichment is downstream work, not VLM output.

### Playwright-MCP

`action.type` ⊂ `{click, type, key, scroll, hover, navigate}` maps 1:1 to MCP tool names. `action.target.label` matches MCP's `element` parameter. No `ref` (which MCP uses to disambiguate from an a11y snapshot), but downstream the synthesizer can snapshot and match on label.

### Mind2Web

`action.type ∈ {click, type}` + `action.value` maps directly. Mind2Web has `SELECT` as a separate verb; we route that through `click` + explicit dropdown handling, or add `select` as a 15th verb if the distinction matters downstream.

### ARGUS

`description` per step is already sentence-segmented. Can be scored for hallucination (ArgusCost-H) and omission (ArgusCost-O) directly. Adding an optional `description_type: action | state | goal` enum would fully align with ARGUS's SUM/VD/DA type classification.

### Whisper / VTT

`{start, end, description}` projection is trivially convertible to either format. The `MM:SS` string format is already Whisper-compatible with minor parsing.

## Prompting the VLMs to emit this schema

**One-shot example in the prompt**, then `response_format={"type": "json_schema", "json_schema": {"name": "video_analysis", "schema": VideoAnalysis.model_json_schema()}}` via [LiteLLM](../entities/litellm.md) for all three model families.

Pydantic class:

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Literal

class Target(BaseModel):
    kind: Literal["element", "coordinate", "app", "url", "keyboard", "region"]
    label: Optional[str] = None
    coordinate: Optional[List[int]] = None

class Action(BaseModel):
    type: Literal[
        "click", "double_click", "right_click", "type", "key", "scroll",
        "drag", "hover", "navigate", "launch_app", "wait", "read", "verify", "other"
    ]
    target: Target
    value: Optional[object] = None  # string / dict / null depending on type

class Step(BaseModel):
    id: int
    start: str
    end: str
    description: str
    intent: str
    action: Action
    observed_state: Optional[str] = None
    expected_outcome: Optional[str] = None

class Environment(BaseModel):
    os: Optional[str] = None
    app: Optional[str] = None
    resolution: Optional[List[int]] = None

class VideoAnalysis(BaseModel):
    video_id: str
    video_duration: str
    overall_goal: str
    environment: Environment
    steps: List[Step]
```

## Connections

### Sources
- [Video-action schemas research notes](../../raw/video-action-schemas-research.md) — full extraction across 14 schemas

### Concepts
- [Structured output for VLM video](structured-output-for-vlm-video.md) — how to actually enforce this schema across Gemini/vLLM/LiteLLM
- [Computer-use evaluation benchmarks](computer-use-evaluation-benchmarks.md) — ARGUS's sentence-type classification that the `description` field aligns with
- [LLM-as-judge methodology](llm-as-judge.md) — scoring the structured output

### Studies
- [VLM computer-use comparison study](../studies/vlm-computer-use-comparison.md) — uses this schema as the expected VLM output format

## Open questions

1. **Will all three VLM families actually emit this schema** via one-shot + `response_format`? Unknown. Pilot required. See [structured output concept](structured-output-for-vlm-video.md) for the pilot plan.
2. **Is 14 verbs the right action vocabulary size**? Smaller (Mind2Web 3, WebArena 12) is easier to learn; larger (Computer Use 17) is more expressive. 14 is a judgment call — may need adjustment based on pilot results.
3. **Should `description_type` (SUM / VD / DA) be added** to align fully with ARGUS? Probably yes for the eval pipeline, adds one enum per step. Decision deferred to after the pilot.
4. **Should `on_error` / `branches` be first-class** for non-linear recordings? The schema is linear-only by design. If the study later covers branching computer-use flows, enrichment required.
5. **Is `value` typing (string / dict / null) going to cause schema validation issues** on vLLM's xgrammar or Gemini's `response_json_schema`? Unclear. May need to flatten into per-type fields (`value_text`, `value_direction`, `value_url`) instead of a union.
