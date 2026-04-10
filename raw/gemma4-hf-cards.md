# Gemma 4 HF model card notes

**Sources**: HF pages for `google/gemma-4-26B-A4B-it` and `google/gemma-4-31B-it`, fetched 2026-04-10
**License**: Apache 2.0

## Family overview

| Variant | Total params | Active params | Layers | Context | Architecture | Vision |
|---|---:|---:|---:|---:|---|---|
| **E2B** | 5.1B | 5.1B | ? | 128K | Dense | Yes |
| **E4B** | 8B | 8B | ? | 128K | Dense | Yes |
| **26B A4B-it** | 25.2B | 3.8B | 30 | 256K | MoE (128 total + 1 shared, 8 active) | Yes (+550M) |
| **31B-it** | 30.7B | 30.7B | 60 | 256K | Dense | Yes (+550M) |

All variants share the **~550M vision encoder** — vision behavior is architecturally identical across variants.

## Architecture (26B MoE A4B-it)

- 25.2B total / 3.8B active
- 30 layers
- 8 active experts / 128 total + 1 shared expert
- Sliding window 1024 tokens
- Hybrid attention: local sliding window interleaved with full global; **final layer is always global**
- 256K context
- Vocab 262K
- Training cutoff: January 2025
- Thinking mode: 26B/31B generate empty thinking tags when thinking is disabled (noise but harmless)

## Architecture (31B-it dense)

- 30.7B dense params
- 60 layers
- Same hybrid attention pattern (1024 sliding window + interleaved global, final layer global)
- Global layers feature **unified K=V with proportional RoPE (p-RoPE)** (Gemma 4 family signature)
- 256K context
- Head dim, num heads, kv heads: **not published on the card**
- Apache 2.0

## Vision details (all variants, same encoder)

- **Vision encoder**: ~550M params (not identified as SigLIP/CLIP on the card)
- **Native image input**: variable resolution, variable aspect ratio
- **Video input**: processed as **frame sequences** (not native temporal)
- **Video constraint**: max ~60 seconds at ~1 FPS default
- **Vision token budget (configurable)**: 70, 140, 280, 560, 1120 tokens per image
  - 70-280: classification, captioning, video understanding
  - 560-1120: OCR, document parsing, fine-grained detail
- **Audio**: NOT supported on 26B/31B (E2B/E4B only)

## Inference framework

**Primary**: HuggingFace Transformers

```bash
pip install -U transformers torch torchvision torchcodec librosa accelerate
```

`torchcodec` is called out explicitly for video. `librosa` is for audio (only useful on E2B/E4B).

**API** uses `AutoModelForMultimodalLM` (not `AutoModelForCausalLM`) and the processor has a `parse_response()` method for handling the thinking-tag wrapper output.

Other frameworks mentioned: llama.cpp, LM Studio, Jan, Ollama (75 quantized variants available).

**vLLM status**: **not mentioned on the card**. Alberto's vllm-kt confirms Gemma 4 26B MoE works via vLLM with TurboQuant (3.88× compression, 100% NIAH) and was tested on RTX 4090, but requires `transformers>=5.5.0`. The card doesn't advertise vLLM support, which means the support is community-maintained rather than google-endorsed.

## Benchmarks (26B A4B, reported on card)

**Vision / document**:
- OmniDocBench 1.5: 0.149 edit distance (lower better)
- MATH-Vision: 82.4%
- MedXPertQA MM: 58.1%
- MMMU Pro: 73.8%

**Long context**:
- MRCR v2 8-needle 128K: 44.1%

**Reasoning**:
- AIME 2026 (no tools): 88.3%
- LiveCodeBench v6: 77.1%
- Codeforces ELO: 1718
- GPQA Diamond: 82.3%
- MMLU Pro: 82.6%

**Video understanding**: **NOT benchmarked** on the card.
**Computer-use tasks**: **NOT benchmarked** on the card.

The absence of video or computer-use benchmarks on the card is notable — it means Gemma 4 is positioned primarily as a text+image model with "oh by the way video works as frame sequences" rather than as a first-class video model.

## Known limitations (from card)

- Training cutoff Jan 2025
- Struggles with sarcasm, figurative language, subtle nuance
- Not a knowledge base — factual accuracy limited by training data
- **Multimodal order dependency**: images/audio must go **before** text in prompts for best performance
- Thinking mode generates empty tags when disabled

## VRAM requirements (estimated, not on card)

| Variant | BF16 full | 4-bit quant (approx) | RTX 4090 24GB? | H100 80GB? |
|---|---:|---:|:---:|:---:|
| E2B (5.1B) | ~10 GB | ~3 GB | ✓ | ✓ |
| E4B (8B) | ~16 GB | ~5 GB | ✓ | ✓ |
| 26B A4B MoE (25.2B) | ~50 GB | ~15 GB | ✗ (BF16), ✓ (4bit) | ✓ |
| 31B dense (30.7B) | ~61 GB | ~18 GB | ✗ (BF16), ✗ (4bit + KV + activations) | ✓ |

For a **proper comparison study**: run 26B MoE A4B (for sweet spot / consumer parity with what Alberto already has data on) + 31B dense (for the open frontier) on H100. Skip E2B/E4B unless we want a mobile-class data point.

## Gotchas for this wiki

1. **Vision token budget is a dial**, not a fixed cost. Need to pick a setting and hold it constant across clips for fair comparison. Default is presumably 280 based on the "video understanding" recommendation.
2. **Max 60 seconds at 1 FPS = 60 frames per video max**. That's the hard ceiling for computer-use clip length.
3. **Framing order matters**: prompt must place video/images before text.
4. **Thinking tags** in output — need to call `processor.parse_response()` or strip them manually for comparable output across models.
5. **Gemma 4 is not a "video first" model**. The vision encoder is image-centric; video is frame sampling + standard image processing underneath. This matters for the study's fairness framing: we're comparing "a video-first model (Molmo 2)" to "an image model with frame sequences (Gemma 4)" to "a video-native frontier API (Gemini)". The architectural assumption behind each differs.
