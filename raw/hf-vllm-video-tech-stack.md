# HF transformers vs vLLM for video VLM inference

**Sources**: HF docs + vLLM docs + local code inspection of `/var/home/Alberto-Codes/Projects/vllm`. Fetched 2026-04-10 via research subagent.

## Working URLs (what we found after multiple redirects)

### HF transformers
- **Primary doc**: `https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/tasks/video_text_to_text.md` (the old `video_llms` page was renamed to `video_text_to_text`)
- **Video processor utilities**: `https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/main_classes/video_processor.md`
- **Gemma 4 model doc**: `https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/model_doc/gemma4.md`

### vLLM
- **Multimodal inputs**: `https://docs.vllm.ai/en/latest/features/multimodal_inputs/` (note trailing slash, not `.html`)
- **Supported models**: `https://docs.vllm.ai/en/latest/models/supported_models/`
- **Local code**: `vllm/model_executor/models/gemma4_mm.py`, `molmo2.py`, `multimodal/video.py`

## HuggingFace Transformers — video input

### Chat-template format

```python
messages = [{"role": "user", "content": [
    {"type": "video", "video": "https://example.com/clip.mp4"},
    {"type": "text", "text": "Describe what is happening."},
]}]
```

Accepts URL, local file path, or pre-decoded numpy/tensor array. A single user message can interleave multiple videos, multiple images, and text.

### Frame extraction backend

**Default**: `torchcodec` (`pip install torchcodec`). Hardware-accelerated, robust on variable frame rate.

If you pass an already-decoded numpy/tensor array, decoding is skipped.

**Fast video processors** batch the whole clip at once using torchvision, with optional `device="cuda"` kwarg and `torch.compile` support.

### Frame count control

Parameters on `processor.apply_chat_template(...)` or `AutoVideoProcessor.__call__`:

- `num_frames=N` — request N frames
- `do_sample_frames=True` — enable frame subsampling
- `fps=...` — sample at this rate instead of a fixed count
- `return_metadata=True` — returns `VideoMetadata` with `total_num_frames`, `fps`, `duration`

**Caveat**: "Specifying `num_frames` does not guarantee the output will contain exactly that number of frames" — each model can enforce its own min/max.

### Per-model video processor

Each model has a `VideoProcessor` subclass (e.g. `Gemma4VideoProcessor`) inheriting from `BaseVideoProcessor` in `video_processing_utils`. Does resize, normalize, convert-to-tensor per frame or batched. Config persists in `video_preprocessing_config.json`.

### Model coverage

**Officially documented** in the video_text_to_text tutorial:
- `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`
- `llava-interleave-qwen-7b-hf`

**Has VideoProcessor** (tested video pathways):
- LLaVA-NeXT-Video
- Qwen2-VL / Qwen2.5-VL / Qwen3-VL
- InternVL / InternVideo
- Video-LLaVA
- **Gemma 4** (via `Gemma4VideoProcessor`; model card lists "Text, Image, Video, and Audio")

**NOT in HF main**: **Molmo 2**. No `model_doc/molmo2.md` exists on main. Molmo 2 video is **vLLM-only** today for open-source serving paths.

### Working example

```python
from transformers import AutoProcessor, LlavaForConditionalGeneration
import torch

model_id = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
processor = AutoProcessor.from_pretrained(model_id, device="cuda")
model = LlavaForConditionalGeneration.from_pretrained(
    model_id, device_map="auto", dtype=torch.float16
)

messages = [{"role": "user", "content": [
    {"type": "video", "video": "https://example.com/clip.mp4"},
    {"type": "text", "text": "Describe what is happening in this video."},
]}]

inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
    num_frames=10, do_sample_frames=True,
).to(model.device)

out = model.generate(**inputs, max_new_tokens=128)
text = processor.batch_decode(
    out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
)[0]
print(text)
```

### Limitations

- Audio track ignored (use "any-to-any" models for audio+video)
- Heavy frame counts blow VRAM
- Sampling caps vary per model
- `torchcodec` must be installed

## vLLM — video input

### Input formats

**Offline (`LLM.generate`)**:
- `multi_modal_data={"video": <numpy frames | torch.Tensor frames>}`
- Video URL/path via Qwen2.5-VL-style helper `process_vision_info`

**OpenAI Chat API**:
```json
{"type": "video_url", "video_url": {"url": "http://.../clip.mp4"}}
```
Accepts HTTP(S) URLs, `data:` URIs, `file://` paths (with `--allowed-local-media-path`).

**Pre-computed embeddings**: enable `--enable-mm-embeds`, pass `video_embeds` tensor.

### Security-relevant env vars

- `VLLM_VIDEO_FETCH_TIMEOUT=30` — default
- `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` — recommended off
- `--allowed-media-domains` — whitelist for URL fetches

### Frame extraction backend

**`cv2.VideoCapture`** (OpenCV) — see `vllm/multimodal/video.py`. **Not torchcodec.**

This is a significant divergence from HF. MP4 works well; exotic containers or VFR clips may need conversion. The `frame_recovery` media_io_kwarg exists precisely because cv2 can fail on corrupt/truncated frames:

```bash
--media-io-kwargs '{"video": {"frame_recovery": true}}'
```

### `--limit-mm-per-prompt` syntax

**Short form** (dot notation):
```bash
--limit-mm-per-prompt.video 1
```

**Basic JSON**:
```bash
--limit-mm-per-prompt '{"video": 1}'
```

**Rich JSON** with memory-profile hints:
```bash
--limit-mm-per-prompt '{"video": {"count": 1, "num_frames": 32, "width": 640, "height": 640}}'
```

These shape **dummy inputs for profiling** — they do NOT resize at runtime. Runtime frame count comes from the model's own HF processor config, not from the CLI flag.

**Disable a modality entirely**: `"video": 0`. Frees KV/activation memory from that tower.

### `--media-io-kwargs`

JSON dict keyed by modality. The only video-specific key documented today is `frame_recovery`. Other keys (`num_frames`, fps) are NOT wired through `--media-io-kwargs`. Per-clip frame counts are a model-processor concern, not a vLLM IO concern.

### Model coverage for video

From `supported_models` table:

| Model | Entry | Modes | Variants |
|---|---|---|---|
| **Molmo 2** | `Molmo2ForConditionalGeneration` | `T + I+ / V` | 4B, 8B, O-7B |
| LLaVA-NeXT-Video | `LlavaNextVideoForConditionalGeneration` | T+V | — |
| Qwen2-VL / 2.5 / 3 | `Qwen2VL...` etc. | T+I+V | — |
| InternVL / InternVideo | — | T+V | — |
| Ernie4.5-VL | — | T+V | — |
| **Gemma 4** | `Gemma4ForConditionalGeneration` | T+I+V | **in code, not yet in docs table** |

**Important**: `T + I+ / V` means text + multi-image **OR** text + video, **not mixed**. You cannot interleave images and video in the same Molmo 2 request via vLLM.

### Gemma 4 video in vLLM (from local code inspection)

File: `vllm/model_executor/models/gemma4_mm.py`

- `Gemma4VideoInputs` class with `pixel_values_videos` field
- `_VIDEO_MAX_FRAMES = 32`
- `_VIDEO_MAX_SOFT_TOKENS = 70` (per frame)
- Plus 2 `boi`/`eoi` boundary tokens + ~6 timestamp tokens per frame
- Dummy-data generation for profiling
- `video_token_id` registered
- Registered in `registry.py` as `Gemma4ForConditionalGeneration`

**Math**: 32 frames × (70 + 2 + 6) = **2,496 tokens max for a Gemma 4 video**. Images are 280 tokens each (4× more than a video frame — video frames are deliberately downscaled).

### Sample `vllm serve` (video-capable)

```bash
# LLaVA-OneVision
vllm serve llava-hf/llava-onevision-qwen2-0.5b-ov-hf \
  --runner generate \
  --max-model-len 8192 \
  --limit-mm-per-prompt '{"video": 1, "image": 0}' \
  --media-io-kwargs '{"video": {"frame_recovery": true}}' \
  --allowed-media-domains commondatastorage.googleapis.com

# Molmo 2-8B
vllm serve allenai/Molmo2-8B \
  --limit-mm-per-prompt '{"video": {"count": 1, "num_frames": 16, "width": 640, "height": 640}}' \
  --trust-remote-code

# Gemma 4 26B A4B (once docs catch up)
vllm serve google/gemma-4-26B-A4B-it \
  --limit-mm-per-prompt '{"video": {"count": 1, "num_frames": 32}}' \
  --trust-remote-code
```

### Known limitations

- Decoder is cv2-only — no av/decord/torchcodec fallback
- `num_frames` is **NOT runtime-configurable via `media_io_kwargs`** — comes from HF processor config
- No streaming / chunked video input
- **Generic "Transformers modeling backend" does NOT support video** — needs a native vLLM model class with video support. The supported-models page is explicit: *"Vision-language models currently accept only image inputs. Support for video inputs will be added in a future release"* applies to the generic fallback path, not to models with hand-written video support

## Side-by-side comparison

| | HF transformers | vLLM |
|---|---|---|
| **Decoder** | torchcodec (robust, HW-accel) | cv2.VideoCapture (fragile on VFR) |
| **Molmo 2 video** | ❌ No model_doc on main | ✅ Native support |
| **Gemma 4 video** | ✅ `Gemma4VideoProcessor` | ✅ Code ships, docs lagging |
| **Runtime `num_frames`** | ✅ `apply_chat_template(num_frames=N)` | ⚠️ Via model-processor HF config, not CLI |
| **`fps` parameter** | ✅ Direct kwarg | ❌ Not exposed |
| **VFR resilience** | ✅ torchcodec | ⚠️ Needs `frame_recovery: true` |
| **Serving loop** | ❌ Per-clip boilerplate | ✅ OpenAI-compat server |
| **KV cache reuse across clips** | ❌ | ✅ Prefix caching |
| **Per-clip iteration for a small study** | ✅ Trivial | ❌ More boilerplate |

## Pragmatic choice for 5-30 clips

**Use HF transformers for the initial comparison study**. Rationale:

1. **Better decoder** — computer-use video is often VFR screen capture; torchcodec handles this cleanly, cv2 needs `frame_recovery`
2. **Identical code for Gemma 4** — `Gemma4VideoProcessor` is the documented path
3. **No serving overhead** — 5-30 clips doesn't need a server; a Python loop is simpler
4. **Gemini stays on Vertex AI** — no open-source serving to worry about

**Reserve vLLM for**:
- **Molmo 2 video** — no HF alternative today
- Throughput studies where batched KV-cache reuse matters
- Specifically benchmarking TurboQuant / KV-cache compression (the point of `../vllm-kt`)

**Apples-to-apples decoder strategy**:
- Decode each clip once with torchcodec → numpy array
- Feed the same numpy array to HF transformers, vLLM, and (re-encoded if needed) Gemini
- Eliminates the decoder backend as a variable in the comparison
- Especially important for computer-use video where decoder differences on VFR content could easily dominate the model-quality signal we're actually trying to measure

## Alternative: LiteLLM + Google ADK (user-requested addition)

**To be researched in the next batch** — pending.

Alberto's `molmo-video-analyzer` README uses:
- **Google ADK** for agent pipelines
- **LiteLLM wrapper** for unified LLM API access
- **ADK evaluation framework** for comparison evaluation

These could replace the hand-rolled inference loop entirely. LiteLLM can front both:
- vLLM-served open models (Molmo 2, Gemma 4) via the OpenAI-compat adapter
- Gemini via the Vertex AI adapter

...with a single unified `litellm.completion()` call. ADK's evaluation framework may also be the right tool for the study's scoring/comparison, replacing LLM-as-judge code we'd otherwise write.

This is the path to investigate in the next research batch. For now, the HF transformers recommendation above assumes direct inference. If we go LiteLLM + ADK, the decoder choice question still matters but the orchestration layer is different.
