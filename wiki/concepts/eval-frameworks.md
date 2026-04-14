---
title: "Evaluation frameworks for VLM computer-use"
type: concept
tags: [eval, deepeval, langfuse, promptfoo, llm-as-judge, programmatic-scorer, open-source]
created: 2026-04-12
updated: 2026-04-12
sources: [gui-vlm-landscape-research]
---

# Evaluation frameworks for VLM computer-use

How to measure whether open-source VLMs actually work on computer-use video — without spending $25/day on Gemini as judge.

## The four layers (from industry consensus)

| Layer | What it measures | Our tool |
|---|---|---|
| **Components** | Do the scripts/tools work? | Standard pytest |
| **Trajectory** | Did the agent take the right steps? | ADK `google.adk.evaluation` (trajectory scoring, tool call counting) |
| **Outcome** | Is the final answer correct? | `programmatic_scorer.py` (deterministic) + LLM-as-judge (subjective) |
| **System monitoring** | Is quality holding in production? | LangFuse dashboards (self-hosted) |

## Recommended stack (all local, $0/day)

| Role | Tool | License | Stars | Why |
|---|---|---|---:|---|
| **Eval runner** | [DeepEval](https://github.com/confident-ai/deepeval) | Apache 2.0 | 14,700 | Pytest-native Python, custom `BaseMetric`, Ollama judge, CI/CD |
| **Deterministic scorer** | `scripts/programmatic_scorer.py` | (ours) | — | Ground-truth action matching. Uncheateable. Wraps as DeepEval `BaseMetric`. |
| **LLM judge** | Gemma 3-27B or Qwen3-30B-A3B via Ollama | Apache 2.0 | — | Per "Judge's Verdict" paper: kappa=0.812 (Gemma 3-27B) or z=0.04 closest-to-human (Qwen3-30B-A3B). Both in Ollama. |
| **Trajectory eval** | ADK `google.adk.evaluation` | Apache 2.0 | — | Agent step counting, tool call efficiency. Already installed. |
| **Score tracking** | [LangFuse](https://github.com/langfuse/langfuse) | MIT | 24,800 | Quality dashboards over time. Self-hostable. Framework-agnostic. |

### Why DeepEval over alternatives

| Framework | Stars | License | Local judge? | Custom Python scorers? | Score tracking? |
|---|---:|---|---|---|---|
| **DeepEval** | 14,700 | Apache 2.0 | Yes (Ollama) | Yes (`BaseMetric`) | Via Confident AI (free tier) |
| Promptfoo | 20,000 | MIT | Yes (Ollama) | Yes (JS/Python) | No built-in dashboard |
| Arize Phoenix | 9,250 | ELv2 | Yes (Ollama) | Yes | Yes (best dashboards) |
| Inspect AI | 1,900 | MIT | Yes (vLLM, Ollama) | Yes ("Scorers") | No |
| Braintrust | — | Proprietary | No (SaaS) | Yes | Yes (SaaS) |
| LangSmith | — | Proprietary | No (SaaS) | Yes | Yes (SaaS) |

DeepEval wins on: Python-native + Ollama judge + custom scorer + open license. LangFuse handles the dashboard/tracking layer that DeepEval lacks.

## Open-source judge models (replace Gemini 2.5 Pro)

Per the **"Judge's Verdict"** paper (arXiv:2510.09738, 54 LLMs tested):

| Model | Type | Agreement metric | Active params | In our Ollama? |
|---|---|---|---:|---|
| **Qwen3-30B-A3B** | Human-like | z=0.04 (closest to human) | 3B (MoE) | Not yet — can pull |
| **Qwen2.5-72B** | Human-like | z=0.14 | 72B | No (too big for 4090) |
| **Gemma 3-27B** | Super-consistent | kappa=0.812 | 27B | **Yes** |
| **Llama 3-70B** | Super-consistent | kappa=0.811 | 70B | No (too big) |
| **Mixtral-8x22B** | Super-consistent | kappa=0.813 | 22B active | No |

**Recommendation**: Gemma 3-27B (already in Ollama, kappa=0.812 exceeds typical human-human agreement) for 4090 work. Qwen3-30B-A3B (pull it, only 3B active) for the most human-like judgments.

## Hallucination filtering (inference-time, no fine-tuning)

Ranked by fit for computer-use VLM outputs:

| Method | Overhead | Training-free? | Approach | Open source |
|---|---:|---|---|---|
| **MARINE** (ICML 2025) | 1.98x | Yes | DETR + object detection grounds output in detected items | [GitHub](https://github.com/Linxi-ZHAO/MARINE) |
| **Woodpecker** | 6-10x | Yes | 5-stage: extract → verify → correct via GroundingDINO | [GitHub](https://github.com/BradyFU/Woodpecker) |
| **DoLa/LayerCD** | 1.2x | Yes | Layer contrastive decoding, stackable with other methods | In HF transformers |
| **Multi-sample consistency** | 3-5x | Yes | Generate N responses, keep consensus claims | Simple to implement |

**MARINE is incompatible with vLLM** — it requires dual forward passes per token (classifier-free guidance), which vLLM's architecture doesn't support (issue #5245). The practical alternative (Option B: inject detected objects into the prompt) was tested with OCR text on Molmo 2-4B (2026-04-13) and **made things worse** (0.231 vs 0.421 ungrounded) — injecting evidence text confused the model into hallucinating ABOUT the evidence rather than the video. Same "anti-hallucination makes it worse" paradox from the prompt sweep. **The winning approach remains split-scoring: let the VLM generate freely, score OCR and VLM outputs independently.** Don't contaminate the VLM's input with grounding evidence.

## Connections

- [LLM-as-judge methodology](llm-as-judge.md) — the existing concept page covering bias taxonomy and calibration
- [Programmatic scorer](../../scripts/programmatic_scorer.py) — our deterministic scorer
- [UI-TARS-1.5](../entities/ui-tars.md) — the model that may eliminate the need for a complex pipeline
- [olmOCR](../entities/olmocr.md) — OCR component, potentially replaceable by UI-TARS or Qwen2.5-VL directly
- [gepa-adk](../entities/gepa-adk.md) — prompt evolution framework, complementary to the eval framework
- [H100 runbook](../runbooks/12-h100-pass3-evolution.md) — where this eval architecture gets deployed
