---
title: "vLLM serving: Molmo 2-8B + Gemma 4-26B A4B + Gemma 4-31B"
type: runbook
tags: [runbook, vllm, molmo2, gemma-4, serving, structured-output]
created: 2026-04-10
updated: 2026-04-10
sources: [hf-vllm-video-tech-stack]
---

# vLLM serving — three open models, three ports

**Purpose**: start three vLLM OpenAI-compatible servers, one per open model, each with structured output enabled. Gemini is an API call, not a serve process.

**Runs on**: RunPod pod (after `03-dataset-sampling.md`).

**Time**: ~5-10 min per model for cold start (weight load + KV cache warmup + CUDA graph capture). ~20-30 min total for all three.

**Memory**: the three models are served **sequentially** (not simultaneously) because they exceed H100 80GB combined. The harness will restart servers between model runs.

## Prerequisites

- `02-runpod-pod-bootstrap.md` completed (vLLM installed, HF cache warm)
- `03-dataset-sampling.md` completed (manifest ready)
- `tmux` installed (for persistent serve processes across SSH drops)

## Serving plan

| Model | Port | Weights | Max context | Notes |
|---|---:|---:|---:|---|
| Molmo 2-8B | 8000 | ~16 GB | 8192 | Qwen3-8B backbone, needs `enable_thinking=false` in requests |
| Gemma 4-26B A4B MoE | 8001 | ~50 GB | 8192 | 3.8B active params, 128 experts / 1 shared |
| Gemma 4-31B dense | 8002 | ~61 GB | 8192 | Largest, tightest H100 fit |

**Port choice**: 8000/8001/8002 are RunPod-friendly (not reserved by nginx on the RunPod template). Avoid 8001 on RunPod PyTorch base if you see it's already in use — check `ss -tlnp | grep 800` first.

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

```bash
vllm serve allenai/Molmo2-8B \
  --port 8000 \
  --host 0.0.0.0 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"video": 1, "image": 0}' \
  --media-io-kwargs '{"video": {"frame_recovery": true}}' \
  --trust-remote-code \
  --structured-outputs-config.backend xgrammar
```

**Flag explanations**:

- `--limit-mm-per-prompt '{"video": 1, "image": 0}'`: allow 1 video per request, disable image tower (Molmo 2 is `T + I+ / V`, image and video are mutually exclusive in one request)
- `--media-io-kwargs '{"video": {"frame_recovery": true}}'`: cv2's forward-scan replacement for corrupted frames on VFR content (psai clips are screen recordings, often VFR)
- `--trust-remote-code`: Molmo 2 uses custom code
- `--structured-outputs-config.backend xgrammar`: enable structured output via xgrammar backend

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

## Step 4: Serve Gemma 4-26B A4B MoE (port 8001)

```bash
# After Molmo 2 is done, stop it:
# Ctrl+C in its tmux pane, wait for "Application shutdown complete"

# Verify GPU is free:
nvidia-smi

# Start Gemma 4-26B A4B:
vllm serve google/gemma-4-26B-A4B-it \
  --port 8001 \
  --host 0.0.0.0 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"video": 1, "image": 0}' \
  --media-io-kwargs '{"video": {"frame_recovery": true}}' \
  --trust-remote-code \
  --structured-outputs-config.backend xgrammar
```

**Note**: `--gpu-memory-utilization 0.85` (slightly lower than Molmo 2's 0.90) because MoE models need more activation memory headroom for expert routing.

**Smoke test**:
```bash
curl -s http://localhost:8001/v1/models | python3 -m json.tool
```

## Step 5: Serve Gemma 4-31B dense (port 8002)

```bash
# Stop Gemma 4-26B first, then:

vllm serve google/gemma-4-31B-it \
  --port 8002 \
  --host 0.0.0.0 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '{"video": 1, "image": 0}' \
  --media-io-kwargs '{"video": {"frame_recovery": true}}' \
  --trust-remote-code \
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

- (empty — first execution pending)
