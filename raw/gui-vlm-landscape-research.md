# GUI/Screen VLM Landscape Research (2026-04-12)

## Key finding: UI-TARS-1.5-7B replaces our hybrid pipeline

ByteDance's UI-TARS-1.5-7B is a Qwen2.5-VL fine-tune specifically for GUI understanding.
- Apache 2.0, 7B, runs on vLLM natively
- ScreenSpot-Pro 49.6%, ScreenSpot-V2 94.2%, OSWorld 27.5%
- Inherits Qwen2.5-VL's OCR (95.7% DocVQA, 864 OCRBench) + adds GUI grounding
- Single model replaces olmOCR (text) + Gemma 4 (actions)
- ~16 GB VRAM BF16, fits on 4090

## ScreenSpot-Pro leaderboard (GUI grounding, higher = better)

| Model | Size | Score |
|---|---|---|
| Qwen3-VL | 32B | 61.8% |
| UI-TARS-1.5 (full) | ? | 61.6% |
| UI-TARS-1.5-7B | 7B | 49.6% |
| GUI-Actor (+verifier) | 7B | 47.7% |
| OmniParser V2 | pipeline | 39.5% |
| UGround-V1 | 7B | 31.1% |
| OS-Atlas-Pro | 7B | 18.9% |
| GPT-4o | proprietary | <2% |

## Eval frameworks (no GCP)

- DeepEval: pytest-native, Apache 2.0, 14.7K stars, Ollama judge, custom BaseMetric
- LangFuse: MIT, 24.8K stars, self-hostable observability + score tracking
- Promptfoo: MIT, 20K stars (acquired by OpenAI Mar 2026), YAML-based
- Inspect AI: MIT, UK AISI, strong vLLM integration

## Judge models (replace $25/day Gemini)

Per "Judge's Verdict" paper (54 LLMs tested, Oct 2025):
- Qwen3-30B-A3B: closest to human judgment (z=0.04), MoE only 3B active
- Gemma-3-27B-it: kappa=0.812, exceeds human-human agreement
- Both already in Alberto's Ollama

## Hallucination filtering (inference-time, no fine-tuning)

- MARINE (ICML 2025): 1.98x overhead, DETR+object detection grounding, best tradeoff
- Woodpecker: 6-10x overhead, post-hoc correction via detection pipeline
- DoLa/LayerCD: 1.2x overhead, layer contrastive decoding, stackable
- VCD: 2x overhead but POPE gains are misleading per NeurIPS 2025 "Mirage" paper
