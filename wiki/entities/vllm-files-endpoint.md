---
title: "vLLM /v1/files endpoint (PR #39003)"
type: entity
tags: [vllm, files-endpoint, multimodal, video, pr-39003, alberto-pr, infrastructure]
created: 2026-04-13
updated: 2026-04-13
status: open-pr
sources: []
---

# vLLM /v1/files endpoint (PR #39003)

Alberto's PR to vLLM adding an OpenAI-compatible `/v1/files` upload endpoint for multimodal inputs. **Solves the base64 video payload bloat** that is the #1 infrastructure blocker for video VLM serving on consumer GPUs.

**PR**: [vllm-project/vllm#39003](https://github.com/vllm-project/vllm/pull/39003)
**Branch**: `feat/direct-multipart-video-upload` (on `Alberto-Codes/vllm`)
**Status**: Open, labels: `documentation`, `frontend`, `multi-modality`
**Created**: 2026-04-04

## The problem it solves

Every video VLM test in the [ceiling study](../studies/vlm-computer-use-capability-ceiling.md) hit the same infrastructure bottleneck: **inline base64 video in JSON inflates the request payload beyond the model's context window.**

| Model | Video tokens (base64) | max_model_len | Result |
|---|---:|---:|---|
| Qwen2.5-VL-7B | 19,651 | 4,096 | **400 Bad Request** — can't use video mode at all |
| UI-TARS-1.5-7B | 19,651 | 4,096 | **400 Bad Request** — same |
| Gemma 4-26B | ~15,000 | 4,096 | Works only at `gpu_memory_utilization=0.85` (22 GB), tight |
| Molmo 2-4B | ~3,000 | 4,096 | Works but limits frame count |

The base64 encoding inflates the video by ~33%, and then the vision tokenizer expands it further into visual tokens. A 60-second MP4 that's 2 MB on disk becomes ~19K tokens in the chat request.

## How the PR fixes it

Instead of inlining the video as `data:video/mp4;base64,...` in the chat message:

1. **Upload once**: `POST /v1/files` with the raw MP4 as multipart form data → returns a file ID
2. **Reference by ID**: Use `vllm-file://<id>` as the `image_url` in subsequent chat completions
3. **Server-side decoding**: vLLM decodes the video on the server, applies the model's native vision tokenizer at the optimal resolution, and manages the token budget directly

The client never needs to base64-encode anything. The server controls the frame sampling and resolution. The token count in the context window reflects actual visual tokens, not base64 inflation.

## Impact on the ceiling study models

| Model | Without PR | With PR (projected) |
|---|---|---|
| **Qwen2.5-VL-7B** | Blocked (19K tokens > 4K context) | **Unblocked** — server-side video decoding fits in 32K context |
| **UI-TARS-1.5-7B** | Blocked (same) | Unblocked (though it failed for other reasons — agent model) |
| **Gemma 4-26B** | Works at 0.85 util, no headroom | More headroom — lower token overhead → room for more frames or longer context |
| **Molmo 2-4B** | ~22 frames at max_model_len=4096 | More frames at same VRAM — server controls frame budget |

**The biggest unlock is Qwen2.5-VL-7B in video mode.** This model has the same OCR backbone as olmOCR (95.7% DocVQA) AND supports native video. If it works with proper video input, it could be the single-model replacement for the entire hybrid pipeline. Currently untestable due to the base64 bloat — the PR directly unblocks it.

## Local availability + test results (2026-04-13)

The branch is checked out at `/var/home/Alberto-Codes/Projects/vllm` (editable install in `.venv/`). The `/v1/files` endpoint is functional and can be served locally with `--enable-file-uploads`.

**Upload works, chat crashes.** Tested with Qwen2.5-VL-7B at `max_model_len=32768`:
- `POST /v1/files` → `200 OK`, file IDs assigned for all 5 psai clips
- `POST /v1/chat/completions` with `vllm-file://<id>` → `500 Internal Server Error`
- Root cause: `RuntimeError: query and key must have the same dtype` — a dtype mismatch in the attention layer during video processing
- The crash is a model-level attention bug in this branch's codebase (likely mixed-precision handling during video token processing), not a file-upload issue
- **Needs debugging in the vLLM fork** before Qwen2.5-VL video mode can be tested via `/v1/files`

## Connections

- [Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) — the primary model this unblocks for video mode
- [olmOCR](olmocr.md) — shares the Qwen2.5-VL backbone; the PR enables testing whether vanilla Qwen2.5-VL can replace the hybrid pipeline
- [Gemma 4](gemma-4.md) — benefits from reduced token overhead
- [Molmo 2](molmo-2.md) — benefits from more frames at same VRAM
- [Capability-ceiling study](../studies/vlm-computer-use-capability-ceiling.md) — the base64 bloat problem is documented in the Qwen2.5-VL and UI-TARS test results
- [H100 runbook](../runbooks/12-h100-pass3-evolution.md) — the PR should be used for all video serving on H100
