# Sibling project: molmo-video-analyzer

**Location**: `../molmo-video-analyzer` (sibling of `molmo-video-analyzer-kt`)
**Ingest date**: 2026-04-10
**Status**: Working PoC as of 2026-03-23 (per the project's infrastructure/README.md)
**Ingest context**: Discovered while debugging the vLLM 0.11 × Molmo 2 failure in runbook 04. Turned out to be Alberto's own working Molmo 2 pipeline — the kt is specifically a knowledge base **for** this project.

## What it is

A video-to-structured-output pipeline:

```
Video Input
  → PySceneDetect splits into scenes
  → vLLM serves Molmo 2 (OpenAI-compatible)
  → per-scene JSON (captions, tracks, events)
  → downstream content synthesis
```

Architecture is hexagonal (ports & adapters) with import-linter enforcement across `application/ adapters/ ports/ domain/ config/`.

## vLLM version — **what's actually running**

| Source | Value |
|---|---|
| README.md line 102 | `vLLM v0.18.0` (**outdated**) |
| infrastructure/README.md line 155 | `vLLM 0.18.0 with Python 3.12` (matches README) |
| **Actual container image pin** | `docker.io/vllm/vllm-openai:latest` — no version tag |
| pyproject.toml | vLLM is **not** a pip dep — runs in a separate container |
| uv.lock | no vllm entry |

**Conclusion**: the README documents v0.18.0 but the actual runtime pulls whatever `vllm/vllm-openai:latest` resolves to at container start. As of 2026-04-10 that's 0.19.0+. This contradicts the "we're stuck on old vLLM" impression — the container is actually current.

**Implication for the kt's runbook 04**: the working flag set published below IS current for vLLM 0.19. We can safely mirror it on the pod without version shifting.

## The working `vllm serve` flag set

**Canonical production version** (from infrastructure/README.md lines 186-201, Molmo 2-8B quality mode):

```bash
podman run -d --name molmo-vllm \
    --device nvidia.com/gpu=0 \
    --security-opt label=disable \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v ~/Projects/molmo-video-analyzer:/data \
    -p 8100:8000 \
    docker.io/vllm/vllm-openai:latest \
    --model allenai/Molmo2-8B \
    --dtype auto \
    --max-model-len 4096 \
    --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.90 \
    --limit-mm-per-prompt '{"image": 4, "video": 1}' \
    --allowed-local-media-path /data \
    --trust-remote-code \
    --enforce-eager
```

**Flag-by-flag analysis** (what matters, what doesn't):

| Flag | Value | Why it matters |
|---|---|---|
| `--model` | `allenai/Molmo2-8B` | 8B is quality mode, 4B is dev/VRAM-constrained |
| `--dtype auto` | — | Picks bf16 on H100, fp16 on older GPUs |
| `--max-model-len` | 4096 | Fits on 24 GB RTX 4090; on H100 80 GB we can safely go 8192 |
| `--max-num-batched-tokens` | 4096 | **Must equal `max-model-len`** (sibling lesson learned: multimodal token counts exceed default batch size) |
| `--gpu-memory-utilization` | 0.90 (8B) / 0.85 (4B) | MoE models and 4B get slightly lower util for expert/activation headroom |
| `--limit-mm-per-prompt` | `'{"image": 4, "video": 1}'` | **JSON format** — the legacy `image=16,video=2` string syntax fails in vLLM 0.18+. Image MUST be > 0 or the model falls back to text-only (we hit this in our runbook 04 first attempt) |
| `--allowed-local-media-path` | `/data` | **Required** for the `file:///data/...` video URL transport path. Without this flag set, local file URLs are rejected by vLLM. |
| `--trust-remote-code` | — | Needed for Molmo 2's custom modeling_molmo2.py code |
| `--enforce-eager` | — | Disables CUDA graphs and inductor compilation. **Much faster startup**, no graph capture stalls on eager-mode custom models |

**Notably absent** (vs runbook 04's original speculation):
- **No** `--media-io-kwargs '{"video": {"frame_recovery": true}}'` — the sibling never sets this despite running on screen-capture video
- **No** `--structured-outputs-config.backend xgrammar` — the sibling doesn't use structured output at all, uses free-form JSON with a prompt-level schema placeholder
- **No** `--model-impl` override — vLLM's automatic detection works for Molmo 2

**One alternate invocation** (scripts/serve-molmo.sh, distrobox-native, NOT container):
```bash
vllm serve "$MODEL" \
    --dtype auto \
    --max-model-len 16384 \
    --limit-mm-per-prompt image=16,video=2 \
    --allowed-local-media-path "$PROJECT_DIR" \
    --enable-auto-tool-choice \
    --tool-call-parser hermes
```

Notes:
- Uses **legacy string format** (`image=16,video=2`) — per infrastructure/README lessons learned this breaks in vLLM 0.18+. This script is stale or targets a distrobox with an older vLLM.
- `--max-model-len 16384` is much larger than the containerized 4096 — possibly for a larger-VRAM host
- `--enable-auto-tool-choice --tool-call-parser hermes` — experimental tool-calling, not used in the production pipeline
- Missing `--enforce-eager` — possibly a newer attempt at CUDA graph mode

**Verdict**: trust the container invocation, not the distrobox script.

## Video payload — the OpenAI content type trick

**Source**: scripts/test-inference.py lines 42-62, confirmed by src/molmo_video_analyzer/adapters/molmo_vllm.py

```python
response = client.chat.completions.create(
    model=model_id,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "video_url",
                    "video_url": {
                        "url": f"file:///data/{clip_path.relative_to(PROJECT_DIR)}"
                    },
                },
                {"type": "text", "text": prompt},
            ],
        }
    ],
    max_tokens=2048,
)
```

**Critical details**:
- Content type is `"video_url"` — **NOT** `"image_url"`, not a custom `"video"` type, not a list of frames
- URL format is `"file:///data/..."` — a `file://` URI pointing to a path **inside the vLLM container** that was mounted via `--allowed-local-media-path`
- No base64 — vLLM reads the file from disk server-side
- Transport: standard OpenAI SDK (`AsyncOpenAI.chat.completions.create`) — vLLM's extension is just adding `video_url` to the content-type menu, everything else is vanilla OpenAI chat completions

**Implication for our LiteLLM harness**: we need to verify LiteLLM passes `video_url` content through to the vLLM provider without rejection or conversion. This is untested in the kt.

**Alternative** for a base64 path (used for single-image tests, scripts/test-inference.py lines 79-118):
```python
{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
```

For our 60s chunked videos on the pod we'll use the `file://` path — chunks live at `/workspace/molmo-video-analyzer-kt/raw/datasets/psai-first-pass/chunks/{uid}_chunkNN.mp4` which maps directly if we use `--allowed-local-media-path /workspace`.

## Prompts — 3 templates, all with `{schema}` placeholder

**captioning.md** — dense scene summary (2-3 sentences), 5 objects, 5 events, under 500 words

**tracking.md** — multi-object tracking with persistent IDs, first/last-appearance timestamps, coordinates

**events.md** — timestamped event detection with pixel coordinates

All three:
- Use `{schema}` placeholder injected at runtime by `molmo_video_analyzer/application/prompts.py`
- Instruct "Respond ONLY with valid JSON matching the schema above"
- **Use prompt-level schema injection, not vLLM's `response_format` enforcement**

This is a meaningful data point for our study's structured-output smoke test: the sibling project **succeeded** with free-form JSON + schema-in-prompt rather than xgrammar-enforced structured output. Question for our study: does this mean the format-tax overhead is low enough that prompt-level JSON is fine, or does it mean the sibling just didn't try xgrammar?

## Experiments that validate Molmo 2 on psai

**Exp 030** (`experiments/exp-030-sop-from-screenrecording/README.md`)

| Field | Value |
|---|---|
| Model | `allenai/Molmo2-8B` FP16 via vLLM |
| Task | Generate SOP from 2-min screen recording |
| Dataset | **PSAI computeruse sample 5** (Squarespace template filtering, 119s, 720p) — same dataset we're using |
| Frame sampling | ~16 frames auto-sampled by vLLM |
| Best prompt | `forensic_v3` (step-by-step with "END OF RECORDING" terminator) |
| Result | 10-step SOP, correctly identified Squarespace, matched ground-truth flow |
| Inference time | **30.5s** on single RTX 4090 |
| Key weakness | Text recognition errors ("QWASPAC" misread for "Squarespace") |

**Exp 031** (`experiments/exp-031-gemma4-sop-from-screenrecording/README.md`)

| Field | Value |
|---|---|
| Model | `google/gemma-4-E4B-it` (8B BF16, native transformers, **not** vLLM) |
| Same dataset + same prompt as Exp 030 |
| Frame sampling | 8 frames (lower due to transformers memory vs vLLM paged attention) |
| Result | 10-step SOP, **better text recognition** (correctly read "Squarespace"), but hallucinated a non-existent "code editor" UI |
| Inference time | 29.6s |
| Head-to-head | Gemma 4 reads text better, Molmo 2 hallucinates less UI |

**Exp 032** (`experiments/exp-032-tq4-sop-from-screenrecording/README.md`)

| Field | Value |
|---|---|
| Target | `google/gemma-4-E4B-it` with TurboQuant TQ4 4-bit KV cache |
| Status | **Integration failed** — two transformers 5.x API incompatibilities |
| Issue 1 | `DynamicLayer.lazy_initialization()` signature changed from single to dual argument |
| Issue 2 | Quantizer reshape mismatch with GQA-expanded tensors |
| TQ4 math | Validated independently on Gemma 2/3 with >0.98 cosine similarity at head_dim=256 |
| Projected VRAM saving | 4.0 GB generation overhead → 1.1 GB (3.76× compression) |
| FP16 baseline output | Correctly identified template page types (SHOP, SERVICES, GALLERY, CONTACT) |

**Implication for our study**:
- Molmo 2-8B on psai clips works end-to-end in ~30s per 2-min clip on a 4090 → on H100 with our 60s chunks, expect 5-15s per chunk, 48 chunks = 4-12 min of Molmo 2 inference
- Text recognition errors are a real failure mode — factor into the judge rubric
- Gemma 4-E4B is runnable via native transformers (not vLLM) if the vLLM path fails
- TQ4 integration with transformers 5.x is broken; not a study path until the upstream fix lands

## Contradictions between sibling docs

**Sweet spot claim**: README line 32 says "PySceneDetect splits longer videos into 30-55s clips (the quality sweet spot)" but `molmo-video-analyzer.toml` line 39 says `max_clip_duration = 16` with the comment "8B sweet spot: 32 frames at 2fps fits in 6144 context". The toml is the runtime truth.

**Our 60s chunks exceed both numbers**: 60s × 2 fps = 120 frames, well over the toml's 32 frames. But we're running at default 1 FPS per the study methodology (60s × 1 FPS = 60 frames), closer to but still above the sweet spot. Worth capturing in discoveries.

**TurboQuant integration**: README claims "All configs benefit from turboquant-vllm TQ4" but Exp 032 shows the integration is currently broken. The README is aspirational; TQ4 is not live.

**LiteLLM + Google ADK mention**: README line 103 says "Orchestration: Google ADK — agent pipelines via LiteLLM wrapper" but pyproject.toml has **neither** google-adk nor litellm as dependencies. These must only be in experiment scripts, not the core package.

## Dependencies (production pyproject.toml)

```
openai>=2.0            # resolved 2.29.0
pydantic>=2.0
pydantic-settings>=2.0
scenedetect[opencv-headless]>=0.6.4   # resolved 0.6.7.1
```

**Absent**: litellm, google-adk, ffmpeg-python, turboquant-vllm (all in dev/experiment scripts only).

## Infrastructure notes (Alberto's laptop, per infrastructure/README.md)

- **Host**: RTX 4090 24 GB, Ryzen 7 7800X3D, 128 GB DDR5, Bazzite 43 (Kinoite), kernel 6.17.7
- **Python**: 3.14.3 host, 3.12 in container
- **Runtime**: Podman 5.8, CDI GPU passthrough via `--device nvidia.com/gpu=0 --security-opt label=disable`
- **NVIDIA driver**: 595.45.04
- **VRAM usage observed**: Molmo 2-4B FP16 ~8-10 GB, Molmo 2-8B FP16 ~17 GB, 4-bit 8B ~5 GB

**Gotchas from lessons learned** (infrastructure/README.md lines 236-245):

1. Legacy mm limits string `image=16,video=2` fails on vLLM 0.18+ → must use JSON format
2. Multimodal token counts exceed default batch → set `--max-num-batched-tokens` equal to `--max-model-len`
3. CUDA OOM with `--max-model-len 16384` on 24 GB → drop to 4096 for 4B on 4090
4. `localhost` connection reset on IPv6 → use `127.0.0.1` explicitly
5. Volume mount at project root yields nested path: `-v ~/Projects/molmo-video-analyzer:/data` → file inside container is `/data/data/tv/clip.mp4` (note the double `/data`)

**`--nvidia` distrobox flag does NOT work** — doesn't inject CUDA libraries. Use CDI always.

## Source code entry points worth knowing

- `src/molmo_video_analyzer/adapters/molmo_vllm.py` (184 lines) — `MolmoVllmAdapter` with `health_check()` and `analyze(video_path, prompt)`
- `src/molmo_video_analyzer/adapters/pyscenedetect.py` (357 lines) — `PySceneDetectAdapter`
- `src/molmo_video_analyzer/application/pipeline.py` (351 lines) — main orchestration
- `src/molmo_video_analyzer/config.py` (410 lines) — Pydantic-settings with TOML loader, lazy factory `create_vision_model()`
- `src/molmo_video_analyzer/application/prompts.py` (100 lines) — template rendering and schema injection

**`MolmoVllmAdapter.analyze()` is the closest analogue** to what our harness needs. Reading it end-to-end before writing the kt's harness is mandatory.
