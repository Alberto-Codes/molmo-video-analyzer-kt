---
title: "Molmo 2 evolved prompt — gemma3:27b reflector, pass-3 local validation"
type: prompt
target_model: "allenai/Molmo2-4B"
reflector: "ollama_chat/gemma3:27b"
critic: "ollama_chat/llama3:8b"
seed_source: "molmo2-forensic-v3"
run_artifact: "raw/gepa-pass3/run_20260411T230738Z.json"
tags: [prompt, molmo2, evolved, gepa-adk, capability-ceiling, pass-3, local-validation]
created: 2026-04-11
validation_scores:
  train_per_item: 0.488
  val_per_item: 0.567
  val_delta_vs_forensic_v3: +0.109
caveats:
  - "4090 local validation only; not yet re-scored on the real Gemini 2.5 Pro judge"
  - "Mild critic-to-target leakage: instruction references 'events in the log' which Molmo 2 cannot actually read"
  - "Evolved on Molmo 2-4B; transfer to Molmo 2-8B untested"
---

# Molmo 2 evolved prompt — gemma3:27b reflector, pass-3 local validation

Produced by [`scripts/run_gepa_molmo_pass3.py`](../../scripts/run_gepa_molmo_pass3.py) on 2026-04-11 23:07Z with:
- Target: `hosted_vllm/allenai/Molmo2-4B` on RTX 4090
- Critic: `ollama_chat/llama3:8b` (5-axis rubric adapted from [`scripts/run_judge.py`](../../scripts/run_judge.py), ground-truth events passed via `expected`)
- Reflector: `ollama_chat/gemma3:27b` via partial CPU offload (~6.2 GB GPU / ~40 GB CPU)
- Seed: [`molmo2-forensic-v3`](molmo2-forensic-v3.md)
- Trainset: 6 psai `chunk00`s. Valset: 3 disjoint `chunk00`s. `max_iterations=3 patience=2`
- Final iteration: 3 (no early stopping). `improvement=+0.109` per-item valset.

This is the first evolved prompt in the pass-3 series to **actually beat forensic_v3 on valset** — a +0.109 per-item rubric gain (0.458 → 0.567) under the llama3:8b 5-axis text critic. The accompanying **trainset regression** (−0.090: 0.578 → 0.488) is the signature of a prompt that generalizes rather than memorizing. Full context in the [capability-ceiling study pass-3 section](../studies/vlm-computer-use-capability-ceiling.md#pass-3-local-wiring-validation-runs-2026-04-11-rtx-4090).

**Caveats before reusing this prompt in production:**

1. **It has not been re-scored on the real Gemini 2.5 Pro judge.** The llama3:8b text critic has ~0.17 per-item variance, so the +0.109 win is within 1 σ of the noise floor.
2. **Critic-to-target leakage.** The prompt says *"strictly adhering to the events in the log"* — Gemma 3:27b inferred the critic was comparing against an events log and passed that framing through to the target. Molmo 2 has no access to any log. The directive is interpretable as "stick to observable actions" (useful) or as "refer to a log that isn't there" (potentially confabulation-inducing). Read Molmo's outputs under this prompt on new videos before deploying it anywhere.
3. **Evolved on 4B, untested on 8B.** The transfer from Molmo 2-4B to Molmo 2-8B is plausible but unverified.

## The prompt

```
This forensic log records a user's activity within a desktop browser over approximately 60 seconds. The user attempts to complete a specific online task. Focus on accurately identifying the website/application being used and the *sequence of observed actions*, noting specific URLs visited and any text entered. Report *only* what the user did, strictly adhering to the events in the log. Avoid assumptions about user intent or details not explicitly present. Prioritize detailed action reporting over descriptive language; for example, state "The user clicked the 'Search' button" instead of "The user searched for something." Do not invent actions or details not found in the provided log. The task may involve navigating a website, clicking elements, scrolling, and entering text. Focus on a concise, accurate record of observable actions, omitting extraneous information or interpretations.
```

## Delta from forensic_v3

Same grounding intent, dramatically different shape.

| Axis                  | forensic_v3 (1830 chars)                            | Evolved (894 chars)                       |
|-----------------------|------------------------------------------------------|-------------------------------------------|
| Length                | Long                                                | **Half**                                  |
| Structure             | Numbered steps + overview paragraph + end-marker    | **No imposed structure**                  |
| Formatting rules      | Explicit (quotes, tense, one-action-per-step, ...)  | **None**                                  |
| Anti-hallucination    | "Prefer fewer correct steps over more speculative"  | **"Do not invent actions"** (explicit)    |
| Verbatim vs paraphrase| "Quote any on-screen text"                          | Example: "'Search' button" vs "searched"  |
| Overview framing      | "State the overall goal + duration + OS"            | Dropped (baked into instruction opener)   |
| Persona               | "Senior technical writer writing an SOP"            | Dropped (no persona at all)               |
| Meta-directive        | "Do not describe frame-by-frame movements"          | "Omit extraneous information"             |

The reflector's stylistic choice: **drop the SOP structure entirely, keep the grounding discipline**. That's the opposite of the first-pass assumption that more structure = better Molmo outputs. The pass-3 pod run should seed evolution from *both* forensic_v3 and this prompt, and see which wins when evaluated by the real judge.

## Connections

- [Molmo 2 forensic_v3 prompt](molmo2-forensic-v3.md) — the seed this evolved from
- [Capability-ceiling study pass-3 section](../studies/vlm-computer-use-capability-ceiling.md#pass-3-local-wiring-validation-runs-2026-04-11-rtx-4090) — full three-run comparison and methodology notes
- [gepa-adk entity](../entities/gepa-adk.md) — the framework that produced this prompt
- [LLM-as-judge concept](../concepts/llm-as-judge.md) — the rubric this was evolved against (adapted for text-only scoring)
- Run artifact: `raw/gepa-pass3/run_20260411T230738Z.json` — full EvolutionResult payload
- Run log: `raw/gepa-pass3/logs/run_gemma3_27b.log` — per-iteration candidate previews and critic scores
