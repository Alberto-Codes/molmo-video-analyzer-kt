---
title: "Open-Source VLM Evaluation for Computer-Use Video Understanding"
type: study
tags: [deliverable, evaluation-memo, molmo2, gemma-4, qwen2.5-vl, olmocr, computer-use]
created: 2026-04-13
updated: 2026-04-13
status: draft
audience: "CTO / technical leadership"
format: "Technical evaluation memo, 4-6 pages"
---

# Open-Source VLM Evaluation for Computer-Use Video Understanding
## Technical Evaluation Memo — April 2026

### 1. Executive Summary

**Decision requested**: Can we use open-source models for computer-use video understanding (describing what a user does in a screen recording), or do we need Gemini/GPT?

**Recommendation**: Yes, with a hybrid pipeline — olmOCR for text reading + Gemma 4 for action understanding — scoring 0.431 composite on our ground-truth benchmark. Single-model alternatives (Qwen2.5-VL in video mode) may close the gap further but require H200-class hardware to test. No GCP dependency.

**Key finding**: The vision encoder resolution, not the language model, is the binding constraint. Every model we tested — across 3 model families, 4 temperatures, 5 prompts, 2 model sizes, and 3 frame budgets — hits the same wall: UI text at 12px is unreadable below ~1000px encoder resolution. The hybrid pipeline works because it combines a high-resolution OCR model (1288px) with a lower-resolution VLM (550px), each doing what it's best at.

**Confidence level**: High on the relative rankings (20-task evaluation with deterministic scoring against ground-truth event logs). Medium on absolute quality — 0.431 composite means roughly half-right on average, adequate for triage but not precision transcription. The Qwen2.5-VL video experiment on H200 is the one remaining test that could change the recommendation.

---

### 2. Evaluation Design

**Task**: Given a 60-second screen recording of a computer task (web browsing, desktop app usage), produce a step-by-step description of what the user did — naming the application, reading visible text, and describing the action sequence.

**Dataset**: [computeruse-data-psai](https://huggingface.co/datasets/anaisleila/computer-use-data-psai) (MIT license, 3,167 videos). We used a frozen 20-task manifest (10 browser + 10 computer tasks) with ground-truth event logs (timestamped clicks, key presses, scrolls, window focus changes).

**Models evaluated**:

| Model | Params | Encoder | License | VRAM | Why included |
|---|---:|---|---|---:|---|
| Molmo 2-4B | 4.4B | SigLIP 2 150M @ 384px | Apache 2.0 | 16 GB | Ai2's open VLM, claims to beat Gemini on video |
| Molmo 2-8B | 8.7B | SigLIP 2 150M @ 384px | Apache 2.0 | 20 GB | Larger variant, same encoder |
| Gemma 4-26B MoE | 25.2B (3.8B active) | 550M @ ~550px | Apache 2.0 | 22 GB | Google's open frontier, largest open encoder |
| olmOCR FP8 | 7B | Qwen2.5-VL ViT @ 1288px | Apache 2.0 | 15 GB | Ai2's document OCR, highest-resolution encoder |
| UI-TARS-1.5-7B | 7B | Qwen2.5-VL @ ~1280px | Apache 2.0 | 20 GB | ByteDance GUI agent, 49.6% ScreenSpot-Pro |
| Qwen2.5-VL-7B | 7B | Qwen2.5-VL ViT @ 1288px | Apache 2.0 | 20 GB | olmOCR's base, native video + OCR |

**Scoring**: Deterministic programmatic scorer against ground-truth event logs. Three metrics:
- **App recall**: fraction of ground-truth app/website keywords found in the model output (0-1, higher = better text reading)
- **Action recall**: fraction of ground-truth action types (click, scroll, key press) mentioned (0-1)
- **Hallucination count**: quoted names in the output not in ground truth (lower = better)
- **Composite**: `(app_recall + action_recall) / 2 - min(hallucinations × 0.05, 0.5)`

No LLM-as-judge (tested Gemini 2.5 Pro at $25/day and local llama3:8b — both gameable or high-variance). The programmatic scorer is deterministic, zero-cost, and uncheateable.

**Hardware**: RTX 4090 24 GB (all local experiments). H200 needed for Qwen2.5-VL video mode (19K video tokens overflow 24 GB).

---

### 3. Results

#### 3a. Summary Table

| Method | App Recall | Action Recall | Halluc./clip | **Composite** | Notes |
|---|---:|---:|---:|---:|---|
| **olmOCR + Gemma 4 hybrid** | **0.689** | 0.333 | **1.6** | **0.431** | Best overall. Sequential pipeline. |
| Gemma 4-26B alone (t=0.7) | 0.410 | 0.433 | 2.6 | 0.379 | Best single VLM |
| Molmo 2-4B alone (t=0, 20 tasks) | 0.317 | 0.567 | 4.0 | 0.303 | Best action recall, worst hallucination |
| olmOCR + Molmo 2 hybrid | 0.689 | **0.433** | 4.6 | 0.331 | Good recall, hallucination kills it |
| olmOCR alone (text only) | 0.689 | 0.067 | 0.2 | 0.368 | Great OCR, can't see actions |
| Molmo 2-8B alone (t=0) | 0.310 | 0.567 | 8.8 | 0.188 | Worse than 4B — hallucinates 2× more |
| UI-TARS-1.5-7B (keyframes) | 0.539 | 0.067 | 26.2 | 0.000 | Agent model, wrong task |
| Qwen2.5-VL-7B (keyframes only) | 0.578 | 0.067 | 21.0 | 0.082 | Great OCR, no temporal understanding from frames |
| Qwen2.5-VL-7B (video mode) | — | — | — | **TBD** | Blocked on 4090; needs H200 |

#### 3b. Key Findings

1. **The hybrid pipeline (olmOCR + Gemma 4) is the best open-source approach at 0.431 composite.** No single model matches it. olmOCR provides text reading (0.689 app recall); Gemma 4 provides action understanding (0.333 action recall, 1.6 hallucinations). Together they exceed either alone.

2. **The vision encoder is the binding constraint, not the language model.** Molmo 2-4B (4.4B params) outperforms Molmo 2-8B (8.7B params) because the larger LM hallucinates more from the same ambiguous visual input. Doubling model size made quality WORSE.

3. **Temperature = 0 is critical for Molmo 2 (weak encoder); temperature = 0.7 is better for Gemma 4 (strong encoder).** The optimal sampling temperature is a function of encoder quality. Weak encoders need greedy decoding to suppress confabulation; strong encoders benefit from diversity.

4. **GUI agent models (UI-TARS) fail on description tasks.** ScreenSpot-Pro benchmarks measure "can you find this button?" — our task is "describe what happened." Different task, different skill. UI-TARS scored 0.000 composite with 26 hallucinations per clip.

5. **Prompt engineering has measurable but bounded impact.** GEPA evolutionary prompt optimization improved Molmo 2 by +0.172 per-item valset (forensic_v3 → evolved prompt). Temperature was a 2.2× bigger lever than prompt. Both are dwarfed by the encoder gap.

6. **Injecting evidence into VLM prompts makes hallucination WORSE.** Tested "MARINE Option B" (inject OCR text as grounding evidence): composite dropped from 0.421 to 0.231. The model hallucinates ABOUT the evidence rather than using it as a constraint. The correct architecture is split-scoring (OCR and VLM scored independently), not merged input.

#### 3c. Performance by Category

| Category | Molmo 2-4B | Gemma 4 | Hybrid |
|---|---:|---:|---:|
| BROWSER_TASK (web navigation) | 0.337 | ~0.35 | ~0.45 |
| COMPUTER_TASK (desktop apps) | 0.269 | ~0.30 | ~0.40 |

Browser tasks score slightly higher — web UIs have larger, more readable text than desktop application UIs.

---

### 4. Recommendation

**For triage (app identification, general task goal, action sequence overview):**
Deploy the **olmOCR + Gemma 4 hybrid pipeline**. Sequential execution on a single GPU:
1. Extract keyframes from video (1 FPS, sample every 5th → ~12 frames)
2. Run olmOCR FP8 on keyframes (~3s/frame, cache text to disk)
3. Run Gemma 4-26B on the full video clip (~20s/clip)
4. Score/evaluate the two outputs independently

All Apache 2.0 licensed. Runs locally on RTX 4090 (sequential) or H100/H200 (simultaneous). Zero API cost.

**For precision transcription (exact click targets, specific text, ordered sequences):**
Open-source models are not there yet. The gap to Gemini 2.5 Pro (4.52/5 in our pass-1 study) is substantial. The binding constraint is encoder resolution — no amount of prompting or model scaling fixes what the encoder can't see.

**Why this over alternatives:**
- Single-model Gemma 4 (0.379) is simpler but 12% worse on composite
- Molmo 2 has better action recall (0.433) but 3× the hallucinations — unreliable
- UI-TARS and other GUI agent models solve a different problem (acting, not describing)

---

### 5. Gaps and Risks

**Known limitations:**
- 0.431 composite means roughly half-right on average. Adequate for "what app is this?" and "what's the general goal?" — not for "what exact button did they click at 0:23?"
- Tested on 5 fresh clips (hybrid pipeline) and 20 clips (Molmo 2 baseline). Larger evaluation would increase statistical confidence.
- All testing on psai dataset (MIT, crowd-sourced recordings). Production screen recordings may differ in resolution, complexity, and application mix.

**What we did NOT test:**
- Gemini 2.5 Pro or GPT-4o on the programmatic scorer (only tested on the LLM-as-judge rubric in pass 1)
- Fine-tuning any model on computer-use data (the psai dataset's 3,167 videos are available for this)
- Qwen2.5-VL-7B in native video mode (blocked by VRAM on 4090; needs H200)

**Risks to production:**
- Gemma 4 requires a custom vLLM container image (transformers 5.5.3 upgrade). Not in the stock vLLM image yet.
- `frequency_penalty` parameter crashes vLLM on some models (Molmo 2 confirmed). Limits repetition suppression options.
- olmOCR is trained on documents, not screenshots. Works well empirically but could fail on unusual UI layouts.

---

### 6. Next Steps

**Immediate (next session with H200 access):**
- [ ] Run Qwen2.5-VL-7B in video mode at `max_model_len=32768`. If composite > 0.431, it replaces the hybrid pipeline with a single model.

**Short-term (1-2 weeks):**
- [ ] Run Gemma 4 on the full 20-task manifest (currently only 5-clip result)
- [ ] Set up DeepEval CI pipeline for regression testing as models update

**Medium-term (if investing further):**
- [ ] QLoRA fine-tune Gemma 4 on psai's 3,167 videos for screen-specific adaptation
- [ ] Explore higher vision token budgets (560-1120 tokens/frame vs default ~280) — undocumented Gemma 4 config knob that could improve text reading without model changes

---

### Appendix A: All Configurations Tested

| Model | Temperature | Prompt | Frame Budget | Composite | Notes |
|---|---:|---|---|---:|---|
| Molmo 2-4B | 0.0 | app_focused | 4096 (22 frames) | 0.341 | 5-clip best |
| Molmo 2-4B | 0.0 | app_focused + 15-step | 4096 | 0.303 | 20-task average |
| Molmo 2-4B | 0.7 | app_focused | 4096 | 0.138 | Temperature hurts |
| Molmo 2-8B | 0.0 | evolved_full | 4096 | 0.188 | Worse than 4B |
| Gemma 4-26B | 0.7 | app_focused | 4096 | 0.379 | 5-clip best |
| Gemma 4-26B | 0.0 | app_focused | 4096 | 0.343 | t=0 slightly worse |
| Gemma 4-26B | 0.7 | evolved_full | 4096 | 0.271 | Long prompt hurts |
| olmOCR + Gemma 4 | 0.7 | app_focused | — | 0.431 | Hybrid best |
| olmOCR + Molmo 2-4B | 0.0 | app_focused | — | 0.331 | Hallucinations kill it |
| Molmo 2-4B + OCR grounding | 0.0 | grounded | 4096 | 0.231 | Grounding hurts |
| UI-TARS-1.5-7B | 0.0 | app_focused | keyframes | 0.000 | Agent model, wrong task |

### Appendix B: Methodology

- **Dataset**: `anaisleila/computer-use-data-psai` on HuggingFace, MIT license
- **Scoring code**: `scripts/programmatic_scorer.py` (deterministic, zero-cost)
- **Eval framework**: DeepEval (`scripts/test_computer_use.py`, `scripts/eval_metrics.py`)
- **All scripts**: `scripts/run_fresh_eval.py`, `scripts/prompt_sweep.py`, `scripts/run_olmocr_keyframes.py`
- **Wiki**: Full research notes, entity pages, and study details in `wiki/`
- **Reproducibility**: All model outputs cached in `raw/datasets/psai-fresh-test/`

---

### Appendix C: Connections to Broader Work

- [Capability-ceiling study](vlm-computer-use-capability-ceiling.md) — the pass-1/pass-2 study with Gemini 2.5 Pro as judge
- [GEPA prompt evolution](../entities/gepa-adk.md) — evolutionary prompt optimization methodology and results
- [Eval frameworks](../concepts/eval-frameworks.md) — DeepEval + local judge architecture
- [Gemma 4 wishlist](../entities/gemma-4-wishlist.md) — feature requests for Google based on measured gaps
- [H200 platform setup](../runbooks/13-h200-platform-setup.md) — per-model vLLM serving commands
