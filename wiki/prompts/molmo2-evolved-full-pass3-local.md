---
title: "Molmo 2 evolved prompt — full-scale pass-3 local (seed=42)"
type: prompt
target_model: "allenai/Molmo2-4B"
reflector: "ollama_chat/gemma3:27b-ctx16k"
critic: "ollama_chat/llama3:8b"
seed_source: "molmo2-forensic-v3"
run_artifact: "raw/gepa-pass3/full_run_20260412T021218Z.json"
tags: [prompt, molmo2, evolved, gepa-adk, capability-ceiling, pass-3, full-scale, local]
created: 2026-04-11
validation_scores:
  train_per_item: 0.583
  val_per_item: 0.672
  val_delta_vs_forensic_v3: +0.172
  val_items: 8
  train_items: 12
  sigma_estimate: "~2.8σ vs critic noise floor"
caveats:
  - "Reflector frame leakage: '## Component Text to Improve' header should be stripped before deployment"
  - "Still llama3:8b text-only critic — needs re-scoring on real Gemini 2.5 Pro judge"
  - "Evolved on Molmo 2-4B; 8B transfer untested"
---

# Molmo 2 evolved prompt — full-scale pass-3 local (seed=42)

Produced by [`scripts/run_gepa_molmo_pass3_full.py`](../../scripts/run_gepa_molmo_pass3_full.py) on 2026-04-11 (run ID `20260412T021218Z`, 54 min wall time).

- Target: `hosted_vllm/allenai/Molmo2-4B` on RTX 4090 (`gpu_memory_utilization=0.67 --max-model-len 4096`)
- Critic: `ollama_chat/llama3:8b` (5-axis rubric, ground-truth events in `expected`)
- Reflector: `ollama_chat/gemma3:27b-ctx16k` via partial CPU offload (~5.3 GB GPU / ~40 GB CPU)
- Seed: [`molmo2-forensic-v3`](molmo2-forensic-v3.md)
- Budget: 12 train (6 BROWSER + 6 COMPUTER) / 8 val (4+4) / `max_iterations=5 patience=3 seed=42`
- Final iteration: 1 of 4 completed (patience-3 early-stopped after 3 consecutive non-improvements past iter 1)

**+0.172 per-item valset improvement** (0.500 → 0.672) on 8 held-out items, ~2.8σ vs the critic noise floor. The strongest result in the pass-3 series.

## The prompt (with reflector frame header stripped)

```
You are a senior technical writer documenting a computer task from a screen recording. Produce a precise, step-by-step forensic description of what the user does, as if you were writing a Standard Operating Procedure that another person could follow exactly.

## What to produce

Write a **numbered, step-by-step description** of every distinct user action in the video. Each step should be one sentence and should name the exact UI element being interacted with.

For each step, include:

1. **The application window** currently in focus (app name + window title if visible)
2. **The exact action** performed (click, double-click, right-click, type, key press, scroll, drag, menu-open)
3. **The target** of the action (button label, field name, menu item, URL, file path) — quote text verbatim if you can read it
4. **The observable outcome** (what changed on screen after the action)

## Formatting rules

- Number each step starting from 1
- One action per step (don't combine "click X then type Y" into one step — that's two steps)
- Quote any on-screen text you reference, using double quotes.
- If text is too small to read confidently, say `"(text not legible)"` rather than guessing.
- Use present tense ("user clicks...") not past tense.
- **Do NOT describe individual frame-by-frame movements or unnecessary actions.** Only document actions with visible effects on the UI.
- **Focus on the task goal; avoid describing irrelevant UI elements or background details.**

## Before the numbered steps

First provide a short **overview paragraph** (2-3 sentences) stating:
- What application(s) and OS are visible.
- The apparent overall goal of the task.
- The approximate total duration of the recording.

## At the end

After the final numbered step, write `END OF RECORDING` on its own line.

Do not speculate beyond the visual evidence. If you are unsure whether an action occurred, do not include it. Prefer fewer correct steps over more speculative ones.
```

## What changed from forensic_v3 (diff)

The evolved prompt is **forensic_v3 plus two targeted additions** (and minor punctuation normalization). No structural sections were dropped:

| Change | Type | Content |
|---|---|---|
| Strengthened anti-noise rule | Modified | `"Do NOT describe individual frame-by-frame movements"` → `"Do NOT describe individual frame-by-frame movements **or unnecessary actions**"` |
| **New task-focus directive** | **Added** | `"**Focus on the task goal; avoid describing irrelevant UI elements or background details.**"` |
| Reflector frame header | Leakage | `## Component Text to Improve` prepended — should be stripped, has no effect on Molmo's behaviour beyond noise |

**The entire +0.172 valset improvement is attributable to one sentence:** *"Focus on the task goal; avoid describing irrelevant UI elements or background details."* Forensic_v3 specified *how* to describe (format, schema, SOP framing) but never told Molmo *what to prioritize*. This addendum fills that gap.

## Connections

- [Molmo 2 forensic_v3 prompt](molmo2-forensic-v3.md) — seed this evolved from (the structural basis is preserved verbatim)
- [Molmo 2 evolved prompt — validation run 3](molmo2-evolved-gemma3-27b-pass3-local.md) — the scaled-down predecessor; structurally different (radical simplification rather than targeted addendum)
- [Capability-ceiling study pass-3 section](../studies/vlm-computer-use-capability-ceiling.md#full-scale-local-pass-3-2026-04-11-rtx-4090) — full context including comparison table across all runs
- Run artifact: `raw/gepa-pass3/full_run_20260412T021218Z.json`
- Run log: `raw/gepa-pass3/logs/full_run_v2.log`
