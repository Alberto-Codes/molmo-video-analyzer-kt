---
title: "molmo-video-analyzer (sibling project)"
type: entity
tags: [project, molmo2, vllm, pyscenedetect, parent-project]
created: 2026-04-10
updated: 2026-04-10
sources: [sibling-molmo-video-analyzer-project]
---

# molmo-video-analyzer — the sibling project

**Alberto's working Molmo 2 video analysis pipeline**, located at `../molmo-video-analyzer`. The `molmo-video-analyzer-kt` knowledge base exists to ground decisions in this project — the kt is metadata FOR the pipeline, not a parallel effort.

**Discovered**: 2026-04-10 while debugging runbook 04's vLLM 0.11 × Molmo 2 incompatibility. The kt was being built from first principles assuming we'd need to figure out the vLLM flag set from scratch; the sibling had the working flag set the whole time.

## What it does

```
Video → PySceneDetect → per-scene vLLM(Molmo 2) → per-scene JSON → downstream synthesis
```

- Input: arbitrary video (screen recordings, Seinfeld clips, etc.)
- Scene splitter: PySceneDetect adaptive detector, not fixed-duration windows
- Model server: vLLM OpenAI-compatible API, containerized via Podman
- Output: structured JSON (captions, object tracks, timestamped events)
- Target use case: generating SOPs, tutorials, and documentation from computer-use screen recordings

## Runtime stack

| Component | Version / Value |
|---|---|
| vLLM | `vllm/vllm-openai:latest` container (runs 0.19+ at pull time; README's "0.18.0" label is stale) |
| Model | `allenai/Molmo2-4B` (dev) / `allenai/Molmo2-8B` (quality) |
| Python (host) | 3.14.3 |
| Python (container) | 3.12 |
| GPU | RTX 4090 24 GB (Alberto's laptop) |
| OS | Bazzite 43 / Kinoite |
| Runtime | Podman 5.8 + CDI GPU passthrough |
| Scene detection | PySceneDetect 0.6.7.1 adaptive |
| Transport | OpenAI Python SDK (`AsyncOpenAI`) with `video_url` content type |
| Orchestration | Custom hexagonal pipeline (`application/ ports/ adapters/` with import-linter) |
| Structured output | Prompt-level `{schema}` placeholder — **NOT** vLLM's `response_format` |

**Notable absences** from `pyproject.toml` that contradict the README's stated tech stack:
- No `litellm`
- No `google-adk`

These appear only in experiment scripts, not the core package. The README's "LiteLLM wrapper + Google ADK" line is aspirational or applies to one-off experiments.

## The working vLLM flag set (load-bearing for the kt study)

```bash
podman run -d --name molmo-vllm \
    --device nvidia.com/gpu=0 --security-opt label=disable \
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

**Why each flag is load-bearing** (ranked by impact on the kt's runbook 04):

1. **`--limit-mm-per-prompt '{"image": 4, "video": 1}'`** — the JSON object form. The legacy string form `image=16,video=2` **breaks** in vLLM 0.18+. Setting `image: 0` triggers the "all modalities set to 0, text-only mode" fallback (we hit this in runbook 04's first attempt).
2. **`--allowed-local-media-path /data`** — without this, the `file:///data/...` video URL transport is rejected. Mandatory for the file-URI path the sibling uses.
3. **`--enforce-eager`** — disables CUDA graphs and inductor compilation. Much faster startup on custom-code models like Molmo 2. The sibling uses it in every production invocation.
4. **`--trust-remote-code`** — loads Molmo 2's custom `modeling_molmo2.py` code.
5. **`--max-num-batched-tokens == --max-model-len`** — multimodal requests can hit the default batch limit; keep them equal. Sibling lesson learned (infrastructure/README lines 236-245).
6. **`--max-model-len 4096`** — fits on 24 GB RTX 4090. On H100 80 GB we can safely double to 8192.
7. **`--gpu-memory-utilization 0.90 / 0.85`** — 0.90 for dense 8B, 0.85 for 4B or MoE models.

**Explicitly NOT set** by the sibling (despite appearing in the kt's original runbook 04 draft):
- No `--media-io-kwargs '{"video": {"frame_recovery": true}}'` — sibling runs on screen-capture video without it and the pipeline works
- No `--structured-outputs-config.backend xgrammar` — sibling uses prompt-level schema injection, not xgrammar enforcement

## Video request payload — the OpenAI extension trick

The kt spent research time in the `structured-output-for-vlm-video` concept page speculating about how to send video to vLLM. The sibling's working answer:

```python
response = client.chat.completions.create(
    model="allenai/Molmo2-8B",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "video_url",
                    "video_url": {
                        "url": "file:///data/raw/datasets/psai-first-pass/chunks/uid_chunk00.mp4"
                    },
                },
                {"type": "text", "text": prompt},
            ],
        }
    ],
    max_tokens=2048,
)
```

- Content type: **`"video_url"`** — a vLLM extension to the OpenAI chat completions API, not a first-class OpenAI type
- URL format: `file:///...` pointing to a path **inside the vLLM container** (or accessible to the vLLM process)
- No base64 by default — vLLM reads the file server-side
- Transport: vanilla `AsyncOpenAI` client — no custom SDK

**Open question for our harness**: does **LiteLLM** pass `video_url` content through to the `hosted_vllm/` provider without rejection? The sibling uses OpenAI SDK directly, not LiteLLM, so this is unverified. Needs a smoke test in runbook 05 before the main harness is finalized.

**Alternate base64 path** (the sibling's `test_image()` function): `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`. Only used for single-image tests, not video.

## Validated empirical data points on psai

The sibling project already ran experiments on the exact same dataset we're using. This cuts the kt's study cold-start.

**Exp 030 — Molmo 2-8B on psai sample 5** (2-min Squarespace screen recording, 119s, 720p):
- **Inference time**: 30.5 seconds on RTX 4090
- **Frame sampling**: ~16 frames auto-sampled by vLLM
- **Output**: 10-step SOP that correctly identified Squarespace and matched ground-truth flow
- **Failure mode**: text recognition errors ("QWASPAC" misread for "Squarespace")
- **Best prompt**: `forensic_v3` (step-by-step with "END OF RECORDING" terminator)

**Exp 031 — Gemma 4-E4B baseline** (same clip, same prompt, native transformers **not** vLLM):
- **Inference time**: 29.6s (~same as Molmo 2-8B)
- **Frame sampling**: 8 frames (lower than Molmo 2 because transformers lacks vLLM's paged attention)
- **Output**: 10-step SOP with **better text recognition** (correctly read "Squarespace") but hallucinated a non-existent "code editor"
- **Head-to-head**: Gemma 4 reads text better; Molmo 2 hallucinates less

**Exp 032 — TurboQuant TQ4 KV cache compression**:
- **Status**: Integration failed on transformers 5.x API changes
- **Two blockers**: `DynamicLayer.lazy_initialization` signature change, quantizer reshape mismatch with GQA-expanded tensors
- **TQ4 math validated** on Gemma 2/3 at head_dim=256 with >0.98 cosine similarity
- **Projected savings**: 4.0 GB gen overhead → 1.1 GB (3.76× compression)

**Implications for the kt study**:
- Molmo 2-8B on a 119s psai clip = 30.5s on 4090 → **our 60s chunks on H100 should be 5-15s per chunk**, making the 48-chunk harness run 4-12 min of Molmo 2 inference (way below the 60-90 min timeline estimate)
- Text recognition is a real failure mode — the judge rubric's UI-element-recognition axis should weight text reading specifically
- Gemma 4-E4B runs fine under native transformers if the vLLM path fails (alternate path)
- TurboQuant is not a study path until upstream transformers 5.x compatibility lands

## Sweet-spot contradiction

The sibling docs disagree with themselves on optimal clip duration:

- **README line 32**: "PySceneDetect splits longer videos into 30-55s clips (the quality sweet spot)"
- **molmo-video-analyzer.toml line 39**: `max_clip_duration = 16` with comment "8B sweet spot: 32 frames at 2fps fits in 6144 context"

The toml is the runtime truth (16s at 2 fps). Our 60s chunks at default 1 FPS = ~60 frames, which is **above** the sibling's runtime sweet spot (32 frames) but **within** the README's aspirational sweet spot (30-55s). We should capture observations on whether Molmo 2 quality degrades at 60 frames per chunk.

## Infrastructure gotchas worth stealing

From `infrastructure/README.md` lessons learned section (lines 236-245), all directly relevant to the kt's runbooks:

1. **Legacy mm-limits string format fails** on vLLM 0.18+ → must use JSON
2. **`--max-num-batched-tokens` must equal `--max-model-len`** — multimodal token counts exceed default batch limit
3. **CUDA OOM with max-model-len 16384 on 24 GB** → drop to 4096 for 4B on 4090 (we have 80 GB on H100, can go 8192)
4. **`localhost` → IPv6 reset** — use `127.0.0.1` explicitly
5. **Volume mount at project root yields nested path**: `-v ~/Projects/molmo-video-analyzer:/data` makes the clip at `/data/data/tv/clip.mp4` inside the container
6. **`--nvidia` distrobox flag does NOT inject CUDA libraries** — always use CDI

## Source entry points worth reading before writing harness code

- `src/molmo_video_analyzer/adapters/molmo_vllm.py` (184 lines) — **`MolmoVllmAdapter` is the closest analogue to what the kt's harness needs**. Implements `health_check()` and `analyze(video_path, prompt)` using `AsyncOpenAI`.
- `src/molmo_video_analyzer/application/pipeline.py` (351 lines) — the main orchestration loop
- `src/molmo_video_analyzer/config.py` (410 lines) — Pydantic-settings + TOML loader + lazy `create_vision_model()` factory
- `src/molmo_video_analyzer/application/prompts.py` (100 lines) — template rendering with runtime schema injection

## Connections

- [Molmo 2 entity](molmo-2.md) — the model this project serves
- [VLM computer-use comparison study](../studies/vlm-computer-use-comparison.md) — the study that draws on this project's working stack
- [HF vs vLLM for video concept](../concepts/hf-vs-vllm-for-video.md) — needs correction against this project's ground truth
- [Structured output for VLM video concept](../concepts/structured-output-for-vlm-video.md) — the sibling's prompt-level approach is an untested alternative to our xgrammar plan
- [computeruse-data-psai entity](computeruse-data-psai.md) — the dataset, which this project already has baselines on (Exp 030/031)
- [Runbook 04 — vLLM serving](../runbooks/04-vllm-serving.md) — the runbook this project's flag set should ground
- [turboquant-vllm project](https://github.com/Alberto-Codes/turboquant-vllm) — Alberto's TQ compression fork (referenced from the vllm-kt wiki)

## Raw research file

- [raw/sibling-molmo-video-analyzer-project.md](../../raw/sibling-molmo-video-analyzer-project.md) — exhaustive extraction with file:line citations
