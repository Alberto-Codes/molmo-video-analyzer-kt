# Video-to-action / SOP / transcript schemas survey

**Source**: research subagent, 2026-04-10. Surveys existing schemas for extracting structured information from computer-use video across three output types:
- (a) NL transcripts with timestamps
- (b) Action sequences (Playwright pseudo-code, pyautogui, action DSLs)
- (c) SOP / process documentation for agent builders

The goal is to identify a minimal unified schema for the VLM comparison study that's compatible with downstream pipelines without coupling the study to any specific one.

## Section 1: Action / trajectory schemas

**Mind2Web** (OSU-NLP). Per-step fields: `action_uid`, `raw_html`, `cleaned_html`, `operation:{op, original_op, value}`, `pos_candidates[]`, `neg_candidates[]`. `op` is one of `CLICK | TYPE | SELECT`. Target elements identified by `backend_node_id` + `tag` + serialized `attributes`. **HTML-centric** — assumes a DOM snapshot per step. Good minimal verb set but tightly coupled to web DOM, no timestamps.

**Browser-Use** (github.com/browser-use/browser-use). Uses Pydantic `ActionModel` — a discriminated union of per-action pydantic models registered via `@controller.action(..., param_model=MyParams)`. Core actions: `open`, `click` (by index), `type`, `screenshot`, `close`, plus `state` (dumps clickable element list). **Index-based targets** (numbered from an overlay on rendered page), not selectors. Minimal action vocab; the "clickable element index" replaces selectors.

**BrowserGym / WorkArena** (ServiceNow). High-level action primitives executed as Python: `click(bid)`, `fill(bid, text)`, `press(bid, key)`, `scroll(direction)`, `select_option(bid, opt)`, plus coordinate fallbacks `mouse_click(x, y)`. `bid` is a backend ID injected into the a11y tree. "Advanced" modes allow raw Playwright code strings. Tight typed primitive vocab + escape hatch.

**Playwright-MCP** (Microsoft). Exposes MCP tools using accessibility-tree snapshots rather than screenshots. Tool vocabulary: `browser_navigate(url)`, `browser_click(element, ref)`, `browser_type(element, ref, text, submit)`, `browser_select_option`, `browser_press_key`, `browser_snapshot`, `browser_hover`, `browser_wait_for`. Each interactive tool takes a human-readable `element` description plus a `ref` ID from the latest snapshot — **a two-field grounding pattern `(element, ref)`**.

**Claude Computer Use** (`computer_20251124`). Schema-less — embedded in the model. Action union: `screenshot, left_click, right_click, middle_click, double_click, triple_click, left_click_drag, left_mouse_down, left_mouse_up, mouse_move, type, key, scroll, hold_key, wait, cursor_position, zoom`. Common fields: `action`, `coordinate:[x,y]`, `text` (for type, key combos, or modifier+click), `scroll_direction`, `scroll_amount`, `duration`, `region:[x1,y1,x2,y2]`. **Pixel-coordinate grounded** — OS-agnostic.

**WebArena action DSL**. Tuple-style Python-like calls: `click [id]`, `type [id] [content] [press_enter]`, `hover [id]`, `press [key_comb]`, `scroll [up|down]`, `new_tab`, `tab_focus [n]`, `close_tab`, `goto [url]`, `go_back`, `go_forward`, `stop [answer]`. Targets are accessibility-tree IDs. **~12 verbs total — most compact canonical DSL.**

**pyautogui** (de facto desktop). Not a schema but a vocabulary: `click(x, y, button)`, `doubleClick`, `moveTo`, `dragTo`, `write(text, interval)`, `press(key)`, `hotkey(*keys)`, `scroll(clicks)`, `screenshot()`. Pixel coordinates, no selectors. **Often used as pseudo-code target for VLM output.**

**SeeClick / ShowUI**. Pure grounding: output is `click (x, y)` where x, y are **normalized [0,1] ratios** of image width/height. Bounding box variant: `(left, top, right, down)`. No action type, no timestamps — the action verb is in the prompt, the model just returns coordinates.

**AITW / AndroidWorld**. Action match uses: `action_type` (TYPE, DUAL_POINT, PRESS_BACK, PRESS_HOME, PRESS_ENTER, STATUS_TASK_COMPLETE, STATUS_TASK_IMPOSSIBLE), plus `touch_point` / `lift_point` normalized coordinates and `typed_text`. Mobile-specific but the `action_type + coord + text` triple is reused widely.

**Common trajectory shape convergence**: essentially everyone converges on `{action_type, target, value}` where `target` is either a coordinate, an element index/ref/bid, or a DOM/a11y selector.

## Section 2: NL transcript + timestamp schemas

**WebVTT / SRT**. Per cue: optional `identifier`, `start`, `end`, `payload` (text). WebVTT adds `settings` (position, alignment, region). Dot decimal for WebVTT (`00:01:23.456`), comma for SRT. **Minimal, universal, flat** — no speaker, no confidence.

**Whisper JSON**. Top-level: `text`, `language`, `segments[]`, optional `words[]`. Each segment: `id`, `seek`, `start`, `end`, `text`, `tokens`, `temperature`, `avg_logprob`, `compression_ratio`, `no_speech_prob`. Word-level (whisper-timestamped / stable-ts): `{word, start, end, confidence}`. **The `start/end/text` triple is the de facto baseline for LLM transcript output.**

**Gemini video native timestamp format**. Uses `MM:SS` tokens embedded inline at ≤1 FPS sampling, `MM:SS.sss` above 1 FPS, `H:MM:SS.sss` for >1 hour. The model was trained to recognize the format both as input (prompt reference) and output. Second-level precision on 2.5 Pro. **Critical for us: Gemini emits these natively if we prompt for them.**

**ARGUS (ICCV 2025)**. Dense caption broken into per-sentence records. Each has `sentence`, `type` (action/state/etc.), `verdict` (grounded/hallucinated/omitted when evaluated against GT). Timestamp association is implicit via ordering. Useful framing: captions are **lists of typed sentences**, not monolithic strings.

**Common transcript shape**: `[{start, end, text}, ...]` is the greatest common denominator. Optional enrichment: `speaker`, `confidence`, `type`, `id`.

## Section 3: SOP / process documentation schemas

**BPMN**. Graph of flow objects: `events`, `activities`, `gateways`, connected by `sequenceFlows`. Supports `preCondition`/`postCondition` on activities, `ProducedAtCompletion` data objects. XML-native; JSON bindings exist but secondary. **Too heavyweight for VLM output.**

**FlowSpec / AWS Step Functions / Azure Logic Apps / Google Workflows**. Lightweight JSON/YAML. Common shape: top-level `name`, `description`, `inputs`, `steps:[{id, name, action, params, next, on_error}]`. Step Functions adds `Type` (Task/Choice/Wait/Parallel). **These are execution engines, not documentation.**

**LangGraph / CrewAI**. State schemas (LangGraph): `TypedDict` / pydantic state object + `nodes` + `edges`. CrewAI: `Task{description, expected_output, agent, tools, context}` + `Agent{role, goal, backstory, tools}`. No native timestamp or precondition fields.

**OpenAI function-calling**. JSON-Schema describing callable tools (`name`, `description`, `parameters:{type:object, properties, required}`). Describes the tool interface, not the workflow — **but every modern "structured output" pipeline uses this dialect.**

**Video-to-SOP commercial tools** (ScreenApp, Kommodo, Glitter, Clueso, Limesync, HeyGen). No published open schema. Observed consumer output: numbered steps with title, description, screenshot thumbnail, optional keyboard shortcut, optional timestamp. Internally they appear to use `{step_number, title, instruction, screenshot_ts, annotations}`.

**VideoGUI** (NeurIPS 2024). Hierarchical three-level structure: high-level plan (procedural subtasks from visuals), middle-level plan (action narrations + target screenshot), atomic actions (click + element). **Best academic precedent for "video → structured procedure".**

**Common SOP shape**: ordered list of steps, each with `intent`, `instruction`, optional `precondition`/`expected_outcome`, optional `action_ref` (pointer to a low-level action).

## Section 4: Common fields across schemas

Fields that recur across ≥3 of the surveyed schemas:

| Field | Where | Purpose |
|---|---|---|
| `start` / `end` or `timestamp` | WebVTT, Whisper, Gemini, VideoGUI | temporal grounding |
| `action_type` / `op` / `action` | Mind2Web, BrowserGym, WebArena, Computer Use, AITW | verb |
| `target` (element/ref/coord) | all action schemas | what is acted on |
| `value` / `text` | Mind2Web, Computer Use, WebArena, Browser-Use | payload |
| `description` / `narration` / `text` | VideoGUI, Whisper, ARGUS | NL explanation |
| `id` / `step_id` | Whisper, BPMN, Step Functions, VideoGUI | ordering / ref |
| `intent` / `goal` | CrewAI, VideoGUI, SOP tools | why |
| `screenshot` / `frame_ref` | Computer Use, VideoGUI, SOP tools | visual anchor |

**Minimum useful set across all three outputs**: `id`, `start_ts`, `end_ts`, `description`, `action_type`, `target`, `value`, `intent`. **Eight fields cover the 80% case.**

## Section 5: Proposed minimal unified schema

A step list where each step simultaneously carries transcript, action, and SOP information. **One record type → all three downstream consumers filter the fields they care about.**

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
    },
    {
      "id": 3,
      "start": "00:07",
      "end": "00:09",
      "description": "User presses Enter to run the search.",
      "intent": "Submit the query",
      "action": {
        "type": "key",
        "target": {"kind": "keyboard"},
        "value": "Enter"
      },
      "observed_state": "Omnibox contains query text",
      "expected_outcome": "Google SERP loads"
    }
  ]
}
```

### Field specification

**Top-level (5 fields)**: `video_id`, `video_duration`, `overall_goal`, `environment`, `steps[]`.

**Per step (10 fields)**: `id`, `start`, `end`, `description`, `intent`, `action.{type, target, value}`, `observed_state`, `expected_outcome`.

**`action.type` — controlled vocabulary** (14 verbs):
`click | double_click | right_click | type | key | scroll | drag | hover | navigate | launch_app | wait | read | verify | other`

This is a **superset of Mind2Web + WebArena's core and a subset of Computer Use**. Covers web, desktop, and mobile.

**`action.target.kind`**: `element | coordinate | app | url | keyboard | region`

**`action.target.label`** is a human-readable description (Playwright-MCP-style).
**`action.target.coordinate`** is optional `[x, y]` in source-image pixels (Computer Use style).
**Either `label` or `coordinate` must be present.** Both is better.

**`start` / `end`**: use Gemini's native `MM:SS` or `H:MM:SS.sss` format — **strings, not floats**, because Gemini natively emits this and Whisper/VTT round-trip cleanly.

## Section 6: Compatibility analysis

### Playwright pseudo-code synthesizer

Needs: action verb, element descriptor (selector or label), value.

**Covered by**: `action.type`, `action.target.label` / `coordinate`, `action.value`.

**Gap**: no CSS/XPath selector — the downstream synthesizer must resolve `label` → selector via a DOM snapshot or use `getByText` / `getByRole`. **This is intentional**: VLMs can't reliably emit selectors without DOM access, and the `label` field matches Playwright-MCP's resolver pattern.

### NL transcript index (search / audit)

Needs: sentences with timestamps, optionally speaker.

**Covered by**: `steps[].description` + `start` / `end`. Flatten `steps` to `[{start, end, text: description}]` and feed directly to any VTT / Whisper-shaped consumer.

**Gap**: no speaker label (computer-use video is typically silent or single-narrator; add `speaker` only if needed).

### SOP generator for agent builder

Needs: ordered steps, intents, preconditions, error paths.

**Covered by**: `id`, `intent`, `observed_state` (serves as precondition), `expected_outcome` (serves as postcondition).

**Gap**: no explicit error/branch paths — this schema assumes **linear recordings**. If source video has conditional branches, enrichment layer must add `on_error` or `branches[]` per step. Also missing: `tools_required`, `access_level`. **These are agent-builder-specific and should live in a separate enrichment layer**, not the VLM output.

### Playwright-MCP compatibility

`action.type` ⊂ `{click, type, key, scroll, hover, navigate}` maps 1:1 to MCP tool names. `action.target.label` matches MCP's `element` parameter. No `ref`, but downstream synthesizer can snapshot and match.

### Mind2Web compatibility

`action.type ∈ {click, type, select}` + `action.value` is a direct subset. Map `select` → `type` or add `select` as a 15th verb if needed.

### ARGUS compatibility

`description` per step is already sentence-segmented; can be scored for hallucination/omission directly. Adding an optional `type: action|state|goal` enum on descriptions would fully align with ARGUS if that evaluation is planned.

### Whisper / VTT compatibility

`{start, end, description}` projection is trivially convertible to either format.

## Recommendation

**Use this schema for the VLM comparison study.** It is 5 top-level + 10 per-step fields, lands squarely in the intersection of:
- **Mind2Web / WebArena** (action vocabulary)
- **Playwright-MCP** (element-by-label grounding)
- **Gemini** (MM:SS string timestamps)
- **VideoGUI** (hierarchical intent + action + state)

All three VLM families can be prompted to emit it with a **one-shot example** because:
- The structure is flat
- The action vocabulary is closed (14 verbs)
- Timestamps use a string format Gemini emits natively and Molmo 2 / Gemma 4 can be constrained to

**The three downstream pipelines** (Playwright replay, NL transcript, SOP synthesis) each consume a strict subset of the fields **without the study having to know or depend on any of them**.

## Sources

- [Mind2Web](https://github.com/OSU-NLP-Group/Mind2Web)
- [Browser-Use](https://github.com/browser-use/browser-use)
- [Browser-Use custom functions](https://docs.browser-use.com/customize/custom-functions)
- [Playwright MCP](https://github.com/microsoft/playwright-mcp)
- [Anthropic computer use tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool)
- [BrowserGym paper](https://openreview.net/pdf/1b24a5f7440999cc3a2c96de2c7917e5fb4cbd5b.pdf)
- [BrowserGym docs](https://browsergym.readthedocs.io/latest/core/core.html)
- [WorkArena](https://arxiv.org/html/2403.07718v5)
- [SeeClick 2401.10935](https://arxiv.org/abs/2401.10935)
- [VideoGUI NeurIPS 2024](https://arxiv.org/abs/2406.10227)
- [ARGUS ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Rawal_ARGUS_Hallucination_and_Omission_Evaluation_in_Video-LLMs_ICCV_2025_paper.pdf)
- [WebVTT W3C spec](https://www.w3.org/TR/webvtt1/)
- [Whisper timestamped](https://github.com/linto-ai/whisper-timestamped)
- [Gemini video docs](https://ai.google.dev/gemini-api/docs/video-understanding)
- [FlowSpec](https://github.com/woodyhayday/FlowSpec)
- [BPMN spec](https://www.bpmn.org/)
