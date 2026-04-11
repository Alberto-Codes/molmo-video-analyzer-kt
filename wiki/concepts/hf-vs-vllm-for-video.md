---
title: "HF transformers vs vLLM for video VLM inference"
type: concept
tags: [hf-transformers, vllm, video, decoder, torchcodec, cv2, inference-stack]
created: 2026-04-10
updated: 2026-04-10
revised_after_first_execution: 2026-04-10
sources: [hf-vllm-video-tech-stack, sibling-molmo-video-analyzer-project]
---

> **⚠️ Corrected 2026-04-10 after runbook 04 first execution + ingest of the sibling `molmo-video-analyzer` project.** Several earlier claims on this page were wrong and have been fixed in-place. Summary of corrections is in the discoveries log at the bottom.

# HF transformers vs vLLM for video VLM inference

**Which open-source inference stack to use for running VLMs on video, and why the decoder backend difference matters for computer-use content specifically.**

Two realistic options for running Molmo 2 and Gemma 4 video inference on local hardware. They differ in decoder, model coverage, and where the friction lives.

## At a glance

| | HuggingFace Transformers | vLLM |
|---|---|---|
| **Decoder backend** | `torchcodec` (hardware-accelerated, VFR-robust) | `cv2.VideoCapture` (fragile on VFR, has optional `frame_recovery`) |
| **Molmo 2 video** | ✅ **Works** via `AutoModelForImageTextToText` + `trust_remote_code=True` (Molmo 2 ships its own `modeling_molmo2.py` + `video_processing_molmo2.py`) | ✅ `Molmo2ForConditionalGeneration` **native in vLLM ≥ 0.19** (not in 0.11) |
| **Gemma 4 video** | ✅ `Gemma4VideoProcessor` documented, **requires `transformers >= 5.5`** | ✅ `Gemma4ForConditionalGeneration` native in vLLM ≥ 0.19, also requires `transformers >= 5.5` (vLLM's default pin is 4.57 which **breaks** Gemma 4 — must force-upgrade after vllm install) |
| **Runtime `num_frames` control** | ✅ `apply_chat_template(num_frames=N, do_sample_frames=True)` | ⚠️ Via HF processor config only; NOT via CLI flag |
| **`fps` parameter** | ✅ Direct kwarg on processor | ❌ Not exposed |
| **VFR resilience** | ✅ torchcodec handles cleanly | ⚠️ `frame_recovery` is optional and the sibling production pipeline doesn't use it |
| **Serving surface** | ❌ Per-clip Python loop | ✅ OpenAI-compatible HTTP server with `video_url` content type |
| **KV cache reuse across clips** | ❌ | ✅ Prefix caching |
| **Sibling project (`../molmo-video-analyzer`) uses** | — | ✅ vLLM in production, for everything |
| **Kt study path (2026-04-10)** | fallback if vLLM fails | **primary**, mirrors sibling's proven stack |

## The decoder question

**HF transformers uses `torchcodec`** (per `docs/source/en/main_classes/video_processor.md`). torchcodec is hardware-accelerated and handles variable frame rate correctly. If you pass a pre-decoded numpy array it skips decoding entirely.

**vLLM uses `cv2.VideoCapture`** (per `vllm/multimodal/video.py`). cv2 is more fragile on odd containers and on variable-frame-rate clips — which is why vLLM has a `frame_recovery` flag in the first place:

```bash
--media-io-kwargs '{"video": {"frame_recovery": true}}'
```

`frame_recovery` forward-scans past corrupted frames on cv2-backed reads. It exists because cv2 can silently produce wrong-timestamp or zero-byte frames on screen recordings and other VFR sources.

**For computer-use video this matters**. Screen recordings are frequently VFR — the recorder captures a frame only when the screen changes, so the "effective FPS" fluctuates. A cv2-only pipeline on VFR content can drop the frames where things actually happen (changes → new frames → possibly skipped or mis-timed).

## Model coverage asymmetry — both frameworks work for both models, with caveats

**Correction 2026-04-10**: an earlier version of this page claimed "Molmo 2 is vLLM-only". That was wrong in both directions:
- Molmo 2 **does** work in HF transformers (via `AutoModelForImageTextToText` + `trust_remote_code=True`, using the custom code shipped in the Molmo 2 HF repo: `modeling_molmo2.py` + `processing_molmo2.py` + `video_processing_molmo2.py` + `image_processing_molmo2.py`)
- vLLM 0.11 does **not** have Molmo 2. Native `Molmo2ForConditionalGeneration` landed in vLLM 0.19 (maybe earlier — we only verified 0.19). vLLM 0.18 ships in the `vllm/vllm-openai:latest` container which the sibling project pins.

### Molmo 2 video: both paths work, vLLM is preferred

**vLLM path** (production, used by the sibling `molmo-video-analyzer` project):
- Requires vLLM ≥ 0.19 (or the `vllm/vllm-openai:latest` container, which resolves to current at pull time)
- `Molmo2ForConditionalGeneration` natively registered
- Serves video via OpenAI-compat API with `video_url` content type (see working code below)
- **Flag set is load-bearing**: must use `'{"image": 4, "video": 1}'` JSON form and `--allowed-local-media-path`

**HF transformers path** (fallback, direct Python loop):
```python
from transformers import AutoProcessor, AutoModelForImageTextToText
processor = AutoProcessor.from_pretrained("allenai/Molmo2-8B", trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    "allenai/Molmo2-8B", trust_remote_code=True, dtype="auto", device_map="auto"
)
# Molmo 2's HF card has full example code for video QA, pointing video QA, and tracking
```
- Molmo 2's HF card ships complete inference examples for video QA, pointing video QA, and tracking
- Uses Molmo 2's custom processor classes (`Molmo2Processor`, `Molmo2ImageProcessor`, `Molmo2VideoProcessor`)
- Requires `trust_remote_code=True` since the model code lives in the HF repo, not transformers itself
- Slower than vLLM (no paged attention or KV reuse) but simpler to integrate when vLLM is unavailable

**Why vLLM is preferred for the kt study**: the sibling project has already validated Molmo 2 on the psai dataset via vLLM (Exp 030, 30.5s inference on a 119s clip). That's our ground truth.

### Gemma 4 video: both work, both pin transformers 5.5

- HF transformers has `Gemma4VideoProcessor` documented, **requires `transformers >= 5.5`** or the `gemma4` architecture isn't recognized
- vLLM 0.19 has `Gemma4ForConditionalGeneration` natively and also works with `transformers >= 5.5`
- **Gotcha** (per Alberto, filed with vLLM team twice): vLLM's default pin is `transformers==4.57.x` which breaks Gemma 4 recognition. After `pip install vllm`, you must force-upgrade: `pip install --upgrade 'transformers>=5.5'`. vLLM 0.19 tolerates the upgrade; earlier vLLM may not.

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

## Working code — vLLM (the sibling project's proven flag set)

**Corrected 2026-04-10** — this replaces the earlier speculative flag set that included `num_frames`, `frame_recovery`, and a zero `image` limit. All three of those were wrong.

```bash
vllm serve allenai/Molmo2-8B \
  --dtype auto \
  --max-model-len 4096 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --allowed-local-media-path /data \
  --trust-remote-code \
  --enforce-eager \
  --port 8000
```

**Flag rationale** (every flag is load-bearing; see [molmo-video-analyzer project entity](../entities/molmo-video-analyzer-project.md) for full analysis):

1. `--limit-mm-per-prompt '{"image": 4, "video": 1}'` — **both must be > 0**. Setting `image: 0` collapses the model into text-only mode because vLLM's multimodal accounting needs at least one image slot. The legacy `image=16,video=2` string form breaks in vLLM ≥ 0.18.
2. `--allowed-local-media-path /data` — **required** for the `file:///data/...` URL transport. Without it, file URLs are rejected.
3. `--trust-remote-code` — loads Molmo 2's `modeling_molmo2.py` etc.
4. `--enforce-eager` — disables CUDA graph + inductor compilation. Much faster startup on custom-code models. The sibling production pipeline uses it in every invocation.
5. `--max-num-batched-tokens == --max-model-len` — multimodal token counts exceed vLLM's default batch size. These must match.
6. `--max-model-len 4096` — fits on 24 GB RTX 4090. On H100 80 GB, 8192 is safe.
7. `--gpu-memory-utilization 0.90` (8B dense) / `0.85` (4B or MoE).

**Explicitly NOT needed** (despite earlier speculation):
- No `--media-io-kwargs '{"video": {"frame_recovery": true}}'` — the sibling production pipeline runs on screen-capture video without it
- No `--structured-outputs-config.backend xgrammar` — the sibling uses prompt-level schema injection instead

Then OpenAI-compat calls (from `scripts/test-inference.py` lines 42-62 in the sibling project):

```python
from openai import AsyncOpenAI
client = AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
resp = await client.chat.completions.create(
    model="allenai/Molmo2-8B",
    messages=[{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": "file:///data/path/clip.mp4"}},
        {"type": "text", "text": "Describe what the user is doing."},
    ]}],
    max_tokens=2048,
)
print(resp.choices[0].message.content)
```

**Critical detail**: content type is `"video_url"` (vLLM extension, not first-class OpenAI), URL is a `file://` URI pointing **inside the server's filesystem** (or the container mount). Use `127.0.0.1`, not `localhost`, to dodge IPv6 reset issues (sibling lesson learned).

**Open question for LiteLLM path**: the sibling uses OpenAI SDK directly. Whether LiteLLM correctly passes `video_url` content through to the `hosted_vllm/` provider is **unverified** — must be smoke-tested before the kt's main harness runs.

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

## Pragmatic choice for this study — corrected 2026-04-10

**Use vLLM ≥ 0.19 for all three open models** (Molmo 2-8B, Gemma 4-26B A4B, Gemma 4-31B) — reasons:

1. **Matches the sibling project's proven stack.** `molmo-video-analyzer` validates Molmo 2-8B on psai via vLLM (Exp 030, 30.5s inference on a 119s clip). We don't need to re-discover the flag set.
2. **Native Molmo 2 support in vLLM ≥ 0.19** makes the HF transformers path redundant for our use case.
3. **OpenAI-compatible HTTP server** lets us front all three open models + Vertex AI Gemini behind a single LiteLLM `completion()` call.
4. **cv2 vs torchcodec is not a real blocker** on psai clips — the sibling runs on similar screen-capture video without `frame_recovery` and gets usable output.
5. **Gemini stays on Vertex AI** regardless.

**HF transformers is the fallback path**, not the primary. Use it if:
- vLLM 0.19 has a regression we can't patch
- We need `torchcodec` pre-decoding (e.g. a decoder-equalization follow-up study)
- We're running Molmo 2 outside a serving context (single ad-hoc inference)

**Reserve vLLM for**:
- Throughput benchmarks where batched KV cache reuse matters
- TurboQuant / KV cache compression studies (the sibling `../vllm-kt` project — note TQ4 integration is currently blocked on transformers 5.x API changes per sibling's Exp 032)
- Production serving where an OpenAI-compat API is required downstream

## Note on the earlier "LiteLLM + Google ADK" claim

An earlier version of this page said "Alberto's `../molmo-video-analyzer` uses Google ADK for agent pipelines and LiteLLM as a unified API wrapper." **This is wrong.** Neither `litellm` nor `google-adk` is in the sibling project's `pyproject.toml` dependencies — they only appear in one-off experiment scripts, not the core package. The sibling uses the **OpenAI Python SDK directly** against vLLM's OpenAI-compat surface, plus its own Pydantic-settings config and hexagonal adapter pattern.

**Implication for the kt**: we can still use LiteLLM in our harness (it wraps OpenAI-compat surfaces fine and gives us a unified adapter for Gemini + vLLM), but we should **verify** LiteLLM correctly passes `video_url` content through to `hosted_vllm/` providers — the sibling doesn't validate this path.

## Connections

- [Molmo 2 entity](../entities/molmo-2.md) — vLLM is the only serving path for Molmo 2 video
- [Gemma 4 entity](../entities/gemma-4.md) — both frameworks work, HF is documented
- [Gemini entity](../entities/gemini.md) — closed-API only, separate surface
- [Video tokenization concept](video-tokenization.md) — how each model counts tokens from frames (complementary to this page's "how each framework extracts frames")
- [HF + vLLM tech stack raw notes](../../raw/hf-vllm-video-tech-stack.md) — full extraction with URLs and code references
- [VLM computer-use study](../studies/vlm-computer-use-comparison.md) — methodology draft uses HF transformers for Gemma 4, vLLM for Molmo 2, Vertex AI for Gemini, with torchcodec pre-decoding as the decoder-equalization strategy

## Open questions

1. **Does cv2 vs torchcodec actually produce different frame content on real computer-use clips**, or is the difference only on pathological VFR? Worth a direct test.
2. **Does LiteLLM pass `video_url` content type through to `hosted_vllm/` providers correctly?** The sibling uses OpenAI SDK directly, not LiteLLM. Our harness plans to use LiteLLM. **Must be smoke-tested in runbook 05 before runbook 06.**
3. **Can we pass pre-decoded frames to vLLM via the OpenAI-compat server**, or only via the offline `LLM.generate` path?
4. **When does the `trust_remote_code` requirement on Molmo 2 go away?** Molmo 2 is HF-compatible today via custom code only. If it lands as a first-class transformers model, the vLLM-and-HF divergence shrinks.

## Discoveries log

- `2026-04-10 23:40` | Claimed "Molmo 2 video is vLLM-only". **Wrong** — Molmo 2's HF repo ships its own `modeling_molmo2.py` + `video_processing_molmo2.py` and works via `AutoModelForImageTextToText` + `trust_remote_code=True`. Also wrong in the other direction: vLLM 0.11 does NOT have Molmo 2; native support is in 0.19. | Corrected the model-coverage table and both code examples.
- `2026-04-10 23:45` | Claimed the vLLM flag set should include `--limit-mm-per-prompt '{"video": {"count": 1, "num_frames": 32, "width": 640, "height": 640}}'` and `--media-io-kwargs '{"video": {"frame_recovery": true}}'`. **Wrong**. The sibling production flag set is `--limit-mm-per-prompt '{"image": 4, "video": 1}'` (JSON form with image > 0 and no shape hints) and does NOT use `frame_recovery`. Setting `image: 0` drops the model into text-only mode. | Replaced the vLLM code example with the sibling's proven flag set.
- `2026-04-10 23:50` | Claimed `../molmo-video-analyzer` uses Google ADK and LiteLLM as its tech stack. **Wrong** — neither is in the sibling's `pyproject.toml`. The README mention was aspirational / experiment-only. The sibling uses OpenAI Python SDK directly. | Rewrote the "LiteLLM + Google ADK" section as a note about the misattribution.
- `2026-04-10 23:55` | Claimed "HF transformers is the best fit for N=5-30 clip comparison study". Now reversed based on the sibling's proven vLLM-first stack and the kt's decision to mirror it. | Pragmatic-choice section rewritten: vLLM is primary, HF transformers is fallback.
