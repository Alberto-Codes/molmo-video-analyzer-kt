---
title: "HF transformers vs vLLM for video VLM inference"
type: concept
tags: [hf-transformers, vllm, video, decoder, torchcodec, cv2, inference-stack]
created: 2026-04-10
updated: 2026-04-10
sources: [hf-vllm-video-tech-stack]
---

# HF transformers vs vLLM for video VLM inference

**Which open-source inference stack to use for running VLMs on video, and why the decoder backend difference matters for computer-use content specifically.**

Two realistic options for running Molmo 2 and Gemma 4 video inference on local hardware. They differ in decoder, model coverage, and where the friction lives.

## At a glance

| | HuggingFace Transformers | vLLM |
|---|---|---|
| **Decoder backend** | `torchcodec` (hardware-accelerated, VFR-robust) | `cv2.VideoCapture` (fragile on VFR, needs `frame_recovery` workaround) |
| **Molmo 2 video** | ❌ No `model_doc/molmo2.md` on main | ✅ `Molmo2ForConditionalGeneration` in supported-models table (4B, 8B, O-7B) |
| **Gemma 4 video** | ✅ `Gemma4VideoProcessor` documented | ✅ `Gemma4ForConditionalGeneration` in code (`gemma4_mm.py`), **not yet in docs table** |
| **Runtime `num_frames` control** | ✅ `apply_chat_template(num_frames=N, do_sample_frames=True)` | ⚠️ Via HF processor config only; NOT via CLI flag |
| **`fps` parameter** | ✅ Direct kwarg on processor | ❌ Not exposed |
| **VFR resilience** | ✅ torchcodec handles cleanly | ⚠️ Needs `--media-io-kwargs '{"video": {"frame_recovery": true}}'` |
| **Serving surface** | ❌ Per-clip Python loop | ✅ OpenAI-compatible HTTP server |
| **KV cache reuse across clips** | ❌ | ✅ Prefix caching |
| **Best fit for N=5-30 clip comparison study** | ✅ | — (unless Molmo 2 required) |

## The decoder question

**HF transformers uses `torchcodec`** (per `docs/source/en/main_classes/video_processor.md`). torchcodec is hardware-accelerated and handles variable frame rate correctly. If you pass a pre-decoded numpy array it skips decoding entirely.

**vLLM uses `cv2.VideoCapture`** (per `vllm/multimodal/video.py`). cv2 is more fragile on odd containers and on variable-frame-rate clips — which is why vLLM has a `frame_recovery` flag in the first place:

```bash
--media-io-kwargs '{"video": {"frame_recovery": true}}'
```

`frame_recovery` forward-scans past corrupted frames on cv2-backed reads. It exists because cv2 can silently produce wrong-timestamp or zero-byte frames on screen recordings and other VFR sources.

**For computer-use video this matters**. Screen recordings are frequently VFR — the recorder captures a frame only when the screen changes, so the "effective FPS" fluctuates. A cv2-only pipeline on VFR content can drop the frames where things actually happen (changes → new frames → possibly skipped or mis-timed).

## Model coverage asymmetry

This is the most surprising finding: **the two frameworks do NOT cover the same models for video**.

### Molmo 2 video: vLLM only

- vLLM ships `Molmo2ForConditionalGeneration` as a native model class; video mode listed as `T + I+ / V` (text+multi-image **or** text+video, not mixed)
- HF transformers has **no** `model_doc/molmo2.md` in the main branch. There's no documented HF video pathway for Molmo 2 today.
- Practical consequence: if the comparison study wants Molmo 2 on video, it has to go through vLLM.

### Gemma 4 video: both work, docs lag code

- HF transformers has `Gemma4VideoProcessor` documented in `model_doc/gemma4.md`
- vLLM has `Gemma4ForConditionalGeneration` fully implemented in `vllm/model_executor/models/gemma4_mm.py` on the main branch, with `_VIDEO_MAX_FRAMES=32`, `_VIDEO_MAX_SOFT_TOKENS=70` per frame, full dummy-data generation for memory profiling
- **But Gemma 4 is not in the published vLLM supported-models table yet.** Code ships ahead of docs.
- Practical consequence: Gemma 4 video on vLLM works if you use a recent main-branch install; HF transformers is the documented safer path.

## `--limit-mm-per-prompt` deep dive (vLLM)

Three forms:

```bash
# Dot notation (simplest)
--limit-mm-per-prompt.video 1

# Basic JSON
--limit-mm-per-prompt '{"video": 1}'

# Rich JSON with memory-profile hints
--limit-mm-per-prompt '{"video": {"count": 1, "num_frames": 32, "width": 640, "height": 640}}'
```

**Important**: the rich form shapes **dummy inputs for memory profiling**. It does **NOT** resize at runtime. Runtime frame count still comes from the model's HF processor config, not from the CLI flag.

**Disable a modality**: `"video": 0` frees the KV and activation memory of that tower. Useful if you want to run Gemma 4 as an image-only model to save VRAM.

## `--media-io-kwargs` deep dive (vLLM)

JSON dict keyed by modality. Only one video-specific key is documented today:

```bash
--media-io-kwargs '{"video": {"frame_recovery": true}}'
```

Other keys like `num_frames`, `fps` are **NOT wired through** `--media-io-kwargs`. Per-clip frame counts are a model-processor concern in vLLM, not an IO concern. This is a source of confusion: you cannot set the frame count per request via CLI; you must set it via the model's processor config (usually `preprocessor_config.json` or equivalent).

## Working code — HF transformers (per-clip loop)

```python
from transformers import AutoProcessor, AutoModelForMultimodalLM
import torch

model_id = "google/gemma-4-26B-A4B-it"   # or E4B, or 31B
processor = AutoProcessor.from_pretrained(model_id, device="cuda")
model = AutoModelForMultimodalLM.from_pretrained(
    model_id, device_map="auto", dtype=torch.bfloat16
)

messages = [{"role": "user", "content": [
    {"type": "video", "video": "/path/to/clip.mp4"},
    {"type": "text", "text": "Describe what the user is doing in this video."},
]}]

inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
    num_frames=32, do_sample_frames=True,
).to(model.device)

out = model.generate(**inputs, max_new_tokens=512)
text = processor.batch_decode(
    out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
)[0]
print(text)
```

Swap `model_id` for any other VLM with `VideoProcessor` support. For Molmo 2: not currently possible via HF — must use vLLM.

## Working code — vLLM (serving loop, Molmo 2)

```bash
vllm serve allenai/Molmo2-8B \
  --limit-mm-per-prompt '{"video": {"count": 1, "num_frames": 32, "width": 640, "height": 640}}' \
  --media-io-kwargs '{"video": {"frame_recovery": true}}' \
  --trust-remote-code \
  --port 8000
```

Then OpenAI-compat calls:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="allenai/Molmo2-8B",
    messages=[{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": "file:///path/to/clip.mp4"}},
        {"type": "text", "text": "Describe what the user is doing."},
    ]}],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

Note: `file://` URLs require `--allowed-local-media-path` on the server side. HTTP(S) URLs are fine by default but should be constrained with `--allowed-media-domains` for safety.

## Decoder-equalization strategy

**The cleanest way to eliminate the cv2-vs-torchcodec variable from the comparison**: decode each clip **once** with torchcodec, save the frames as a numpy array (or list of PIL images), and feed the same array to both frameworks.

```python
import torchcodec.decoders as decoders
import numpy as np

decoder = decoders.VideoDecoder("/path/to/clip.mp4")
# Get exactly the frame indices you want — both models see identical frames
frame_indices = list(range(0, 32))  # 32 frames sampled at stream rate
frames = decoder.get_frames_at(indices=frame_indices).data.numpy()
# frames shape: (N, C, H, W) uint8 — feed to either framework
```

HF transformers accepts pre-decoded arrays directly in the `video` field of chat-template content. vLLM accepts them via `multi_modal_data={"video": [frames]}` in the offline `LLM.generate` path.

**For the study**, this means: decode once, run all three model families on exactly the same frames. Decoder variance is removed from the comparison.

## Pragmatic choice for this study

**Use HF transformers for the initial comparison study** — reasons:

1. **Better decoder** (torchcodec handles VFR computer-use video cleanly)
2. **Documented path for Gemma 4 video** (vs code-only on vLLM)
3. **Per-clip loop is simpler** for 5-30 clips than spinning up a server
4. **Gemini stays on Vertex AI** regardless — no open-source inference for the closed frontier

**Use vLLM specifically for Molmo 2** — no HF alternative today.

**Reserve vLLM for**:
- Throughput benchmarks where batched KV cache reuse matters
- TurboQuant / KV cache compression studies (the sibling `../vllm-kt` project)
- Production serving where an OpenAI-compat API is required downstream

## Alternative: LiteLLM + Google ADK (pending research)

Alberto's `../molmo-video-analyzer` uses **Google ADK** for agent pipelines and **LiteLLM** as a unified API wrapper. LiteLLM could front both:
- vLLM-served open models (Molmo 2, Gemma 4) via OpenAI-compat adapter
- Gemini via the Vertex AI adapter

...with a single `litellm.completion()` call across all three model families. ADK also has a **built-in evaluation framework** that could replace hand-rolled LLM-as-judge scoring for this study.

**This path is pending research in the next ingest batch.** The HF transformers recommendation above assumes direct inference. If we adopt LiteLLM + ADK, the decoder-backend question still matters but the orchestration layer is different.

## Connections

- [Molmo 2 entity](../entities/molmo-2.md) — vLLM is the only serving path for Molmo 2 video
- [Gemma 4 entity](../entities/gemma-4.md) — both frameworks work, HF is documented
- [Gemini entity](../entities/gemini.md) — closed-API only, separate surface
- [Video tokenization concept](video-tokenization.md) — how each model counts tokens from frames (complementary to this page's "how each framework extracts frames")
- [HF + vLLM tech stack raw notes](../../raw/hf-vllm-video-tech-stack.md) — full extraction with URLs and code references
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — methodology draft uses HF transformers for Gemma 4, vLLM for Molmo 2, Vertex AI for Gemini, with torchcodec pre-decoding as the decoder-equalization strategy

## Open questions

1. **Does cv2 vs torchcodec actually produce different frame content on real computer-use clips**, or is the difference only on pathological VFR? Worth a direct test.
2. **Can we pass pre-decoded frames to vLLM via the OpenAI-compat server**, or only via the offline `LLM.generate` path? If server-only pre-decoded input is possible, we can equalize decoders without breaking the vLLM serving surface.
3. **When will Molmo 2 land in HF transformers as a documented model_doc?** If it's imminent, the vLLM-only constraint goes away and HF transformers becomes the single choice for everything open-source.
4. **What's the exact torchcodec install story on RunPod H100?** We know HF transformers docs say `pip install torchcodec` but runtime GPU accel may need specific CUDA versions. Worth a runbook page.
