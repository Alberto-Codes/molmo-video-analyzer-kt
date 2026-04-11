---
title: "vLLM serving: Molmo 2-8B + Gemma 4-26B A4B + Gemma 4-31B"
type: runbook
tags: [runbook, vllm, molmo2, gemma-4, serving, structured-output]
created: 2026-04-10
updated: 2026-04-10
execution_log: [2026-04-10]
sources: [hf-vllm-video-tech-stack, sibling-molmo-video-analyzer-project]
---

# vLLM serving — three open models, three ports

**Purpose**: start three vLLM OpenAI-compatible servers, one per open model, each with structured output enabled. Gemini is an API call, not a serve process.

**Runs on**: RunPod pod (after `03-dataset-sampling.md`).

**Time**: ~5-10 min per model for cold start (weight load + KV cache warmup + CUDA graph capture). ~20-30 min total for all three.

**Memory**: the three models are served **sequentially** (not simultaneously) because they exceed H100 80GB combined. The harness will restart servers between model runs.

**vLLM version requirement**: **≥ 0.19**. vLLM 0.11 does NOT have `Molmo2ForConditionalGeneration` in its model registry — it falls back to a generic `TransformersForMultimodalLM` path that only sees the `image` modality, which combined with our original `image: 0` flag produced the "all modalities set to 0, running in text-only mode" silent failure. vLLM 0.19 has native Molmo 2 and Gemma 4 support. Verified 2026-04-10.

**Prerequisites**

- `02-runpod-pod-bootstrap.md` completed (vLLM ≥ 0.19 installed, HF cache warm)
- `03-dataset-sampling.md` completed (manifest + chunks ready)
- `tmux` installed (for persistent serve processes across SSH drops)
- **Critical post-install step**: after `uv pip install vllm`, force `transformers>=5.5` back on top. vLLM's default pin is `transformers==4.57.x` which **breaks Gemma 4** recognition. vLLM 0.19 tolerates the upgrade. (Filed upstream with the vLLM team twice by Alberto as of 2026-04-10.)

## Serving plan

| Model | Port | Weights | Max context | Notes |
|---|---:|---:|---:|---|
| Molmo 2-8B | 8000 | ~16 GB on load, ~70 GB with KV cache | 8192 | Qwen3-8B backbone, needs `enable_thinking=false` in requests |
| Gemma 4-26B A4B MoE | **8010** | ~50 GB | 8192 | 3.8B active params, 128 experts / 1 shared |
| Gemma 4-31B dense | **8020** | ~61 GB | 8192 | Largest, tightest H100 fit |

**Port choice**: 8000 is free. **Port 8001 is reserved by RunPod's nginx** (verified 2026-04-10 — also 8081, 7270, 7861, 9091, 3001). Use 8010 and 8020 for the Gemma servers to avoid conflict. Verify on a fresh pod with `ss -tlnp | grep -E ":(800[0-9]|8010|8020)" || echo free`.

**Max model length**: 8192 tokens is enough for the study (60s clips at 1 FPS × 70 tokens/frame = ~2,200 vision tokens + ~1,500 tokens of prompt + ~2,000 tokens of output = ~5,700 peak). Can raise to 16384 if we want headroom.

## Step 1: Start a tmux session for the servers

```bash
tmux new -s vllm-servers -d
tmux attach -t vllm-servers
```

The rest of this runbook assumes you're inside the tmux session so the server survives SSH drops.

Load env:
```bash
source ~/.runpod_env
```

## Step 2: Serve Molmo 2-8B (port 8000)

**Flag set corrected 2026-04-10** against the sibling `molmo-video-analyzer` project's proven production invocation. See [sibling project entity](../entities/molmo-video-analyzer-project.md) for the full analysis.

```bash
export PYTHONUNBUFFERED=1   # so tee actually flushes the log
vllm serve allenai/Molmo2-8B \
  --port 8000 \
  --host 0.0.0.0 \
  --dtype auto \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --allowed-local-media-path /workspace \
  --trust-remote-code \
  --enforce-eager \
  --structured-outputs-config.backend xgrammar
```

**Flag explanations**:

- `--limit-mm-per-prompt '{"image": 4, "video": 1}'` — **JSON format**. Legacy string form `image=4,video=1` breaks on vLLM ≥ 0.18. **Image must be > 0** — setting `image: 0` triggers vLLM's "all modalities set to 0, running in text-only mode" silent fallback (we hit this on the 2026-04-10 first-execution attempt).
- `--allowed-local-media-path /workspace` — **mandatory** if we want to pass `file:///workspace/...` URLs to vLLM. Without this, local file URLs are rejected.
- `--max-num-batched-tokens 8192` — **must equal `--max-model-len`**. Multimodal token counts exceed the default batch size; sibling lesson learned (infrastructure/README.md).
- `--enforce-eager` — disables CUDA graphs and inductor compilation. Much faster startup on custom-code models like Molmo 2. The sibling production pipeline uses it in every invocation.
- `--trust-remote-code` — Molmo 2's custom `modeling_molmo2.py` etc. lives in its HF repo.
- `--structured-outputs-config.backend xgrammar` — our study still plans to use xgrammar-enforced structured output; sibling uses prompt-level schema injection instead. Runbook 05's smoke test decides which path we stick with.
- `--dtype auto` — picks bf16 on H100.
- `PYTHONUNBUFFERED=1` — without this, `tee` buffers several KB before flushing, making the serve log appear frozen for 2+ minutes. Sets Python's stdout to line-buffered.

**Explicitly NOT set** (in the original runbook draft but dropped after discovering the sibling doesn't use them):
- **No** `--media-io-kwargs '{"video": {"frame_recovery": true}}'` — the sibling production pipeline runs on screen-capture video without it
- **No** `--model-impl` or architecture override — vLLM 0.19's auto-detect works for Molmo 2
- **No** `enable_thinking=false` server flag — that's a per-request `chat_template_kwargs` concern, not a serve flag

**Wait for**:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

**This takes ~3-5 min** for model load + KV cache profile + CUDA graph capture.

**Smoke test** (in a separate shell window or tmux pane):

```bash
curl -s http://localhost:8000/v1/models | python3 -m json.tool
```

**Expected**:
```json
{
  "object": "list",
  "data": [{"id": "allenai/Molmo2-8B", "object": "model", ...}]
}
```

## Step 3: Pause point

**Molmo 2 runs first in the study.** After the smoke test (`05-smoke-test.md`) and the Molmo 2 portion of the main harness (`06-harness-execution.md`) complete, come back here and:

1. Stop Molmo 2 server: in its tmux pane, `Ctrl+C` then wait for cleanup
2. Verify GPU memory freed: `nvidia-smi` should show 0-5 GB used
3. Start Gemma 4-26B A4B on port 8001

**Why sequential**: 16 GB (Molmo 2) + 50 GB (Gemma 4 26B) + 61 GB (Gemma 4 31B) = 127 GB, doesn't fit on H100 80GB. One at a time.

## Step 4: Serve Gemma 4-26B A4B MoE (port **8010**)

```bash
# After Molmo 2 is done, stop it:
# Ctrl+C in its tmux pane, wait for "Application shutdown complete"

# Verify GPU is free:
nvidia-smi

# Start Gemma 4-26B A4B:
export PYTHONUNBUFFERED=1
vllm serve google/gemma-4-26B-A4B-it \
  --port 8010 \
  --host 0.0.0.0 \
  --dtype auto \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --allowed-local-media-path /workspace \
  --trust-remote-code \
  --enforce-eager \
  --structured-outputs-config.backend xgrammar
```

**Note**: `--gpu-memory-utilization 0.85` (slightly lower than Molmo 2's 0.90) because MoE models need more activation memory headroom for expert routing.

**Smoke test**:
```bash
curl -s http://localhost:8010/v1/models | python3 -m json.tool
```

## Step 5: Serve Gemma 4-31B dense (port **8020**)

```bash
# Stop Gemma 4-26B first, then:

export PYTHONUNBUFFERED=1
vllm serve google/gemma-4-31B-it \
  --port 8020 \
  --host 0.0.0.0 \
  --dtype auto \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --allowed-local-media-path /workspace \
  --trust-remote-code \
  --enforce-eager \
  --structured-outputs-config.backend xgrammar
```

**Note**: `--gpu-memory-utilization 0.92` (highest) because 31B dense is the tightest fit and every GB counts.

## Step 6: Quick structured output sanity check

**Before the full smoke test**, verify structured output actually works on at least one model with a text-only prompt (zero-effort check):

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "allenai/Molmo2-8B",
    "messages": [{"role": "user", "content": "Say hi and state the current year."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "greeting",
        "schema": {
          "type": "object",
          "properties": {
            "greeting": {"type": "string"},
            "year": {"type": "integer"}
          },
          "required": ["greeting", "year"]
        }
      }
    }
  }' | python3 -m json.tool
```

**Expected**: a response containing `{"greeting": "Hi!", "year": 2026}` or similar.

**If this fails with a schema error**: xgrammar backend may not be working. Try:
```bash
# Restart with outlines backend instead
vllm serve ... --structured-outputs-config.backend outlines
```

**If this works but the video+schema combo fails in runbook 05**: that's the multimodal+structured open question we expected. Fall back per the [structured output concept](../concepts/structured-output-for-vlm-video.md) fallback hierarchy.

## Server control cheatsheet

```bash
# List tmux sessions
tmux ls

# Attach to vllm-servers session
tmux attach -t vllm-servers

# Inside tmux: switch panes with Ctrl-b then arrows
# Split horizontally: Ctrl-b "
# Split vertically: Ctrl-b %
# New window: Ctrl-b c
# Kill current pane: Ctrl-b x

# Detach (leave server running): Ctrl-b d

# Kill a specific server from outside tmux
PID=$(lsof -t -i:8000)
kill $PID

# Check GPU memory usage
nvidia-smi --query-gpu=memory.used,memory.free --format=csv

# Check which process has a port
lsof -i:8000
```

## Checklist before the smoke test

- [ ] Molmo 2-8B serving on port 8000 and `/v1/models` endpoint responds
- [ ] Text-only structured output sanity check passes on Molmo 2
- [ ] Server logs show no errors, CUDA graph capture completed
- [ ] GPU memory within expected range (check `nvidia-smi`)
- [ ] tmux session persists across SSH drops

**All boxes ticked?** → `05-smoke-test.md`

## Troubleshooting

- **`OSError: Address already in use`**: port taken. Kill the previous process: `kill $(lsof -t -i:8000)`.
- **CUDA OOM during load**: lower `--gpu-memory-utilization` (try 0.85 for Molmo 2, 0.80 for Gemma 4 26B, 0.88 for Gemma 4 31B). Trade KV cache room for model room.
- **`max-model-len` rejected**: some models have hard caps below 8192. Drop to 4096 and re-test.
- **xgrammar not loading**: check vLLM version. `--structured-outputs-config.backend` was renamed from `--guided-decoding-backend` in vLLM 0.8.x. If on an older version, use the old flag name.
- **Molmo 2 `trust-remote-code` refused**: vLLM version doesn't know how to load Molmo 2 yet. Check that Molmo 2 is in the supported-models table for your vLLM version.
- **Gemma 4 fails with transformers version error**: `pip install transformers>=5.5.0` — older versions don't know Gemma 4.
- **Slow CUDA graph capture (>5 min)**: normal for 31B models on H100. Be patient.
- **Server accepts connections but every request 500s**: check the model's thinking mode config. Qwen3 backbone (Molmo 2-8B) may need `enable_thinking=false` passed per-request via `chat_template_kwargs`.

## Discoveries log

_Format: `YYYY-MM-DD HH:MM | discovery | mitigation`._

- `2026-04-10 23:35` | **Port 8001 is reserved by RunPod's nginx** on the runpod/pytorch base image. Starting vLLM on 8001 would collide silently. Also reserved: 8081, 7270, 7861, 9091, 3001. | Shifted Gemma 4 ports from 8001/8002 to 8010/8020. Added `ss -tlnp` check to Step 1.
- `2026-04-10 23:40` | First Molmo 2 serve attempt **crashed on tokenizer init** with `AttributeError: TokenizersBackend has no attribute all_special_tokens_extended`. Root cause: vllm 0.11.0 + transformers 5.5.3 incompatibility. | Initially hot-patched `vllm/transformers_utils/tokenizer.py:99` with a `getattr` fallback. Later obsolete: vllm 0.19 refactored the caching code path and no longer calls that attribute.
- `2026-04-10 23:45` | Second attempt booted but vLLM logged `TransformersForMultimodalLM has no vLLM implementation, falling back to Transformers implementation` followed by `All limits of multimodal modalities supported by the model are set to 0, running in text-only mode`. **Molmo 2 was running but in text-only mode, silently ignoring the video input.** Root cause: vLLM 0.11 has no `Molmo2ForConditionalGeneration` in its registry (only `MolmoForCausalLM` = Molmo 1, image-only). The fallback Transformers path only sees `image` modality, and our original `image: 0` flag zeroed it out. | **Two fixes required**: (a) upgrade vLLM to ≥ 0.19 which has native `Molmo2ForConditionalGeneration`, (b) use `'{"image": 4, "video": 1}'` with image > 0. Flag set now mirrors the sibling `molmo-video-analyzer` project's proven production invocation.
- `2026-04-10 23:46` | `uv pip install vllm` installed vllm 0.11.0 — 8 versions behind. Investigated and found current release is 0.19.0. | Explicit `uv pip install --upgrade vllm` (or pin `vllm>=0.19`). Runbook 02's dependency install should also pin `>=0.19`.
- `2026-04-10 23:50` | `uv pip install vllm>=0.19` **downgraded transformers from 5.5.3 to 4.57.6** to satisfy vllm's default pin. This **breaks Gemma 4** (gemma4 architecture isn't recognized in transformers < 5.5). Per Alberto: "it's a bad vllm thing I asked them to fix it twice now". | After `uv pip install vllm`, run `uv pip install --upgrade 'transformers>=5.5'` to force transformers back up. vLLM 0.19 tolerates the upgrade. Both `Molmo2ForConditionalGeneration` and `Gemma4ForConditionalGeneration` appear in the registry with this combo. Added this step to the runbook 02 prerequisites.
- `2026-04-10 23:51` | The serve log file (`tee`-d from the tmux window) appeared frozen for 2+ minutes after start — no output at all while vLLM was actively running (per `ps`). Root cause: Python's stdout is block-buffered when piped (not line-buffered as in a tty). | Added `export PYTHONUNBUFFERED=1` to every serve invocation. Logs now flush line-by-line.
- `2026-04-10 23:55` | The runbook's original flag set was speculative: `--limit-mm-per-prompt '{"video": 1, "image": 0}'` + `--media-io-kwargs '{"video": {"frame_recovery": true}}'` — both wrong. The sibling `molmo-video-analyzer` project's production invocation uses `'{"image": 4, "video": 1}'` (image > 0) and no `frame_recovery`. | Rewrote Steps 2/4/5 with the sibling's proven flag set. Added `--dtype auto`, `--max-num-batched-tokens` equal to `--max-model-len`, `--allowed-local-media-path /workspace`, `--enforce-eager`.
- `2026-04-10 23:56` | After the corrected flag set, Molmo 2 loaded successfully: `Resolved architecture: Molmo2ForConditionalGeneration`, weight shards 1-8 loaded in ~90s, GPU climbed from 0 → 17 GB (weights) → 70.9 GB (with KV cache), `Application startup complete` at 00:26. Text-only structured output sanity check returned `{"greeting": "Hello", "year": 2020}` — xgrammar working end-to-end. | Molmo 2 portion of runbook 04 complete. Gemma 4 portion untested as of commit time.
- `2026-04-10 23:58` | vLLM 0.19 logged `Forcing --disable_chunked_mm_input for models with multimodal-bidirectional attention`. This is an automatic correction, not a failure. | No action needed, documented for future triage.
- `2026-04-10 23:58` | vLLM 0.19 logged two `Molmo2Processor defines image_processor_class = 'AutoImageProcessor', which is deprecated. Register the correct mapping in AutoImageProcessor instead.` warnings. Same for `AutoVideoProcessor`. | Benign — Molmo 2's processor_config.json uses the older registration style. Doesn't affect inference.
