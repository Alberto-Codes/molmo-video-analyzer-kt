---
title: "Prerequisite verifications for capability-ceiling pass 2"
type: runbook
tags: [runbook, capability-ceiling, verification, gemma-4, molmo-2, chat-template, fps-override]
created: 2026-04-10
updated: 2026-04-11
execution_log: [2026-04-10, 2026-04-11-corrected-post-pod]
sources: [vlm-computer-use-capability-ceiling]
---

# Prerequisite verifications for capability-ceiling pass 2

Two yes/no questions that have to be answered before the [capability-ceiling study](../studies/vlm-computer-use-capability-ceiling.md) can run, because their answers change the study's scope and cost:

1. **Is vLLM's OpenAI-compat endpoint applying Gemma 4's chat template correctly** when the first-pass harness hits it via LiteLLM's `hosted_vllm/` provider? If yes, the first-pass Gemma 4 scores are trustworthy and the capability-ceiling study's Gemma columns are expected to move <0.2 points. If no, the first-pass Gemma scores were under a methodology handicap and need to be re-run.
2. **Can vLLM 0.19's `--media-io-kwargs`** force Molmo 2 to sample video at 2 FPS (Molmo 2's native default) instead of vLLM's default ~1 FPS, without editing `video_preprocessor_config.json` in the HF cache? If yes, the capability-ceiling Molmo 2 path is straightforward. If no, we have to either patch the cached config file (invasive) or fall back to HF transformers direct via `AutoModelForImageTextToText` (slower, different transport).

Both run on the **laptop** (no pod needed, no pod cost). Budget: ~15-30 min total.

## Pre-flight: clear the GPU

```bash
# Check what's using the GPU
nvidia-smi

# Podman containers using nvidia CDI
podman ps -a --filter "label=nvidia" 2>/dev/null
podman ps -a 2>/dev/null | grep -iE "(vllm|ollama|molmo|gemma)"

# Stop any running model servers
podman stop molmo-vllm 2>/dev/null
podman stop molmo-vllm-serve 2>/dev/null
systemctl --user stop ollama.service 2>/dev/null   # if Alberto is running Ollama

# Verify GPU is free
nvidia-smi --query-gpu=memory.used --format=csv
```

Expected: 0-500 MiB used after stopping containers. If still high, find the process via `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` and kill it.

## Verification 1: Gemma 4 chat template via vLLM OpenAI-compat

**Hypothesis to test**: LiteLLM's `hosted_vllm/` provider passes `messages=[...]` through to vLLM's `/v1/chat/completions` endpoint, which applies `tokenizer.apply_chat_template()` server-side. If that's correct, the first-pass harness was already getting Gemma 4's chat template applied.

### Approach A: tokenizer-only inspection (zero GPU cost)

```bash
source .venv-kt/bin/activate  # or any venv with transformers + huggingface_hub installed
python3 << 'PYEOF'
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it")
print("Chat template present:", tok.chat_template is not None)
print("Chat template length:", len(tok.chat_template or ""))
print()

messages = [
    {"role": "user", "content": "Describe this screen recording in detail."},
]
rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("Rendered prompt (first 400 chars):")
print(rendered[:400])
print()
print("Rendered prompt length:", len(rendered))
PYEOF
```

**Expected output**: a non-empty `chat_template` field, and a rendered prompt containing Gemma's turn markers (`<start_of_turn>user`, `<end_of_turn>`, `<start_of_turn>model`).

If the rendered prompt looks like raw text without Gemma's turn markers, Gemma 4's chat template is broken in this transformers version and needs investigation.

### Approach B: source trace (also zero GPU cost)

Check vLLM's handler for `/v1/chat/completions` to confirm it calls `apply_chat_template`:

```bash
source /workspace/.venv-mvakt/bin/activate  # or the laptop venv with vllm installed
grep -rn "apply_chat_template" $(python3 -c "import vllm, os; print(os.path.dirname(vllm.__file__))") | head -10
```

**Expected**: multiple hits in `vllm/entrypoints/openai/chat_utils.py` or similar. If `apply_chat_template` is called on the tokenizer before the model forward pass, the server-side chat template application is confirmed.

### Decision matrix

| Approach A result | Approach B result | Verdict |
|---|---|---|
| Chat template present, renders turn markers | `apply_chat_template` called in vLLM's chat handler | ✅ First pass was correct; capability ceiling doesn't need to re-run Gemma 4 |
| Chat template present, renders plain text (no turn markers) | Either | ⚠️ transformers version issue; investigate tokenizer_config.json |
| Chat template missing | Either | ❌ Gemma 4 transformers integration broken; needs different version |
| Any | `apply_chat_template` NOT called in vLLM's chat handler | ⚠️ vLLM is NOT applying the template server-side; LiteLLM's `hosted_vllm/` provider sends raw strings; first pass Gemma 4 was underperforming. Capability ceiling MUST re-run Gemma |

**If the verdict is ✅**: mark this prerequisite resolved in the capability-ceiling study page and skip the Gemma re-run.

**If the verdict is ⚠️ or ❌**: document the failure mode, and plan the capability-ceiling Gemma columns to explicitly apply the chat template via a custom harness path (build the rendered string client-side and send it as a raw `/v1/completions` call, bypassing the chat-completions endpoint).

## Verification 2: Molmo 2 FPS override via --media-io-kwargs

**Hypothesis to test**: vLLM 0.19's `--media-io-kwargs` flag can accept `{"video": {"fps": 2}}` and will apply the override at video-decoding time, such that Molmo 2 samples at 2 FPS instead of vLLM's default rate. If true, the capability-ceiling Molmo 2 path just adds one flag. If not, we have to patch `video_preprocessor_config.json` in the HF cache (invasive) or use HF transformers direct.

### Approach A: inspect Molmo 2's video_preprocessor_config.json (zero GPU cost)

```bash
ls ~/.cache/huggingface/hub/models--allenai--Molmo2-*/snapshots/*/video_preprocessor_config.json 2>/dev/null
cat ~/.cache/huggingface/hub/models--allenai--Molmo2-*/snapshots/*/video_preprocessor_config.json 2>/dev/null
```

**Expected**: a JSON file with fields like `max_num_frames`, `fps`, `target_fps`, or `num_frames`. Read the current default values. If the file doesn't exist, check `preprocessor_config.json` instead — Molmo 2 may store video settings there.

**What to look for**:
- `fps`: current default FPS (if present). Molmo 2's paper says 2 FPS — if this file says 1 FPS, vLLM is using its own default, not Molmo 2's native.
- `max_num_frames`: hard cap on frame count per video.
- `num_frames`: default frame budget.

### Approach B: vLLM serve with --media-io-kwargs, inspect logs (needs GPU)

```bash
# Serve Molmo 2-8B (or 2-4B if VRAM is tight) with fps override
vllm serve allenai/Molmo2-8B \
    --port 8000 \
    --host 0.0.0.0 \
    --dtype auto \
    --max-model-len 8192 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.90 \
    --limit-mm-per-prompt '{"image": 4, "video": 1}' \
    --allowed-local-media-path $HOME \
    --trust-remote-code \
    --enforce-eager \
    --media-io-kwargs '{"video": {"fps": 2, "num_frames": 32}}' \
    2>&1 | tee /tmp/molmo2-fps-test.log
```

Wait for `Application startup complete`, then send one test video:

```bash
curl -s http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "allenai/Molmo2-8B",
        "max_tokens": 50,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": "file:///path/to/any/short/video.mp4"}},
                {"type": "text", "text": "How many distinct scenes do you see?"}
            ]
        }]
    }'
```

Check the vLLM serve log for lines mentioning frame count, fps, or sampling:

```bash
grep -iE "(frame|fps|sample)" /tmp/molmo2-fps-test.log | head -20
```

**Expected**: log lines showing the effective frame count and/or FPS applied to the video. If the fps=2 override worked, you should see ~2 FPS × clip_duration frames sampled. If it was ignored, you'll see vLLM's default (~1 FPS).

### Decision matrix

| Approach A result | Approach B result | Verdict |
|---|---|---|
| `video_preprocessor_config.json` says `fps: 2` already | Logs show 2 FPS applied | ✅ Native default is already 2 FPS; the first pass was NOT handicapping Molmo 2 on FPS — the "Molmo 2 at 1 FPS" assumption in the study page is wrong and should be corrected. Capability ceiling study's H1 hypothesis needs revision. |
| `video_preprocessor_config.json` says `fps: 1` | Logs show 2 FPS applied (override worked) | ✅ vLLM `--media-io-kwargs` overrides config file; capability ceiling study can use the flag directly |
| `video_preprocessor_config.json` says `fps: 1` | Logs show 1 FPS applied (override ignored) | ⚠️ Override silently failed; capability ceiling Molmo 2 must either patch the config file or use HF transformers direct |
| `video_preprocessor_config.json` missing | Either | Search `preprocessor_config.json` and `processing_molmo2.py` for FPS handling; may be hardcoded in Python |

**If verdict is the first ✅**: big news — the capability ceiling study's H1 premise is wrong. Molmo 2 was ALREADY running at 2 FPS in the first pass. Revise H1 to "Molmo 2 gains <0.3 points from config tuning" and de-prioritize the Molmo 2 re-run.

**If verdict is the second ✅**: the capability ceiling study can proceed as scaffolded. Add `--media-io-kwargs '{"video": {"fps": 2}}'` to the Molmo 2 serve flags.

**If verdict is ⚠️**: document the failure, escalate to HF transformers direct for Molmo 2 in this study. Slower but cleaner.

## Executing the verifications

Budget: ~30 min if both run clean, longer if either hits unexpected behavior. Neither needs a pod. Neither commits files to git until results are in.

Document results inline in this runbook's Results section below.

## Results — 2026-04-10 (laptop, RTX 4090)

Both verifications executed on Alberto's laptop against the pre-existing `vllm/vllm-openai:latest` container running Molmo 2-8B on port 8100 (from the sibling `molmo-video-analyzer` project). No pod cost. Total time ~15 min.

### Verification 1 — Gemma 4 chat template — ✅ FIRST PASS WAS CORRECT

**Approach A (tokenizer-only inspection)**. Loaded both `google/gemma-4-26B-A4B-it` and `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` tokenizers on CPU via `transformers 5.5.3 + jinja2 3.1.6`. Both have working chat templates (16448 chars for the full variant, 12045 for AWQ). Rendered a simple user message:

```
<bos><|turn>user
You are analyzing a screen recording of a user performing a computer task. Describe what happens in this video in detail.<turn|>
<|turn>model
<|channel>thought<channel|>
```

**Significant new finding**: Gemma 4's chat template includes a **built-in `<|channel>thought<channel|>` reasoning channel**. When the template is applied, the model starts generation inside a thought channel that transitions into the final output channel. This is Gemma 4's native thinking mode — analogous to Gemini's reasoning tokens but baked into the chat template itself rather than an API flag.

**Approach B (vLLM source trace)**. Grepped the running container's vLLM installation:

```
/usr/local/lib/python3.12/dist-packages/vllm/renderers/hf.py:439:def safe_apply_chat_template(
/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/pooling/score/utils.py:360:            full_prompt = safe_apply_chat_template(
```

Plus multiple renderer-specific files (`deepseek_v32.py`, `grok2.py`, etc.) that call `tokenizer.apply_chat_template(...)` on the inbound messages. The HF renderer path is the one Gemma 4 follows. **Confirmed**: vLLM's chat completions endpoint applies the model's chat template server-side before forwarding to inference.

**Cross-check on first-pass output**. Inspected the first row of `raw/model-outputs/first-pass/gemma4-26b-a4b-full.parquet` — Gemma 4's response is clean structured markdown starting with `"This video is a screen recording..."`, **no** `<|channel`, `<|turn>`, or `thought` markers leaking through. The thinking phase happened invisibly server-side, the final-channel output was clean.

**Verdict**: ✅ First-pass Gemma 4 runs were methodologically correct. The chat template was applied. The thinking channel was handled natively. Gemma 4's first-pass scores (26B A4B: 3.671, 31B dense: 3.824) are trustworthy. The capability-ceiling study does NOT need to re-run Gemma 4 targets for chat-template reasons.

**Bonus finding worth documenting in [entities/gemma-4.md](../entities/gemma-4.md)**: Gemma 4 has a native thinking channel similar to Gemini's reasoning mode. It's not documented in our current Gemma 4 entity page, and it's a non-trivial operational detail — e.g. if you bypass `apply_chat_template` and build prompts manually, you lose the thinking phase. This is also part of why Gemma 4 is heavier per token than it seems from frame count alone.

### Verification 2 — Molmo 2 FPS override — ⚠️ MECHANISM ≠ WHAT I THOUGHT, BUT H1 STILL HOLDS

**Approach A (inspect `video_preprocessor_config.json`)**. Read the config from both Molmo 2-4B and Molmo 2-8B cached snapshots:

```json
{
  "sampling_fps": 2,
  "max_fps": 2.0,
  "num_frames": 384,
  "size": {"height": 378, "width": 378},
  "do_sample_frames": true,
  "frame_sample_mode": "uniform_last_frame"
}
```

Both variants identical. **Molmo 2's native default is 2 FPS with a 384-frame cap.** My earlier claim in the study page that "Molmo 2 was handicapped to ~1 FPS in the first pass" was **wrong about the mechanism** — the config was never at 1 FPS.

**Also corrected**: the vision resolution is **378×378**, not 384×384. The study page had this wrong in caveat 3 — SigLIP 2 at 378² not 384². Pixel-arithmetic downgrades are still real, just slightly different numbers.

**Approach B (probe frame count against the running container)**. Sent 15s, 30s, and 60s clips of `soup-nazi-clip02-soupstand.mp4` (a 60s Seinfeld clip, trimmed) to Molmo 2-8B via the container on localhost:8100:

| Clip length | `prompt_tokens` returned | Implied video tokens (~prompt - 100 text) | Frames (÷81 tok/frame) | **Effective FPS** |
|---|---:|---:|---:|---:|
| 15s | 2839 | 2739 | **~34** | **2.3** |
| 30s | 2849 | 2749 | **~34** | 1.1 |
| 60s | 2769 | 2669 | **~33** | 0.55 |

**The frame count is fixed at ~33-34 per call, regardless of clip duration.** It's not a vLLM flag thing and it's not the `sampling_fps=2` config getting ignored — it's a **frame budget cap** that dominates. The container's `max_model_len=6144`, so in theory ~6144/81 ≈ 75 frames fit; vLLM reserves some budget for text prompt + output, and Molmo 2's video processor rounds / buckets the target to ~33 frames per clip. Likely a hardcoded bucket in `processing_molmo2.py` or vLLM's Molmo 2 runner.

**The `sampling_fps=2` config is respected up to the fixed frame budget**:
- At 15s clips, the 33-frame budget × the 2 FPS target = 33 frames spread over the first 15s at 2 FPS = **matches the paper's native sampling rate**.
- At 60s clips, the same 33 frames get thinned across 60s = effective 0.55 FPS = **4× worse temporal density than native**.

**Implications for the capability-ceiling study**:

1. **H1 is still right in direction and magnitude** (Molmo 2 recovers 0.5-1.5 points from 15s chunking) but **needs a mechanism correction**. The gain isn't from "overriding FPS from 1 to 2"; it's from "shortening chunks so the fixed ~33-frame budget actually achieves Molmo 2's native 2 FPS sampling". Update H1's explanation in the study page.
2. **`--media-io-kwargs` does NOT need to be set** for this. Just change the chunk duration. The config is already at 2 FPS.
3. **The total frame bandwidth for Molmo 2 at the capability-ceiling chunking increases 2.8×** for a 210s browser task: from 5 × 33 = 165 frames at 60s chunks to 14 × 33 = 462 frames at 15s chunks. More chunks, same budget per chunk, much denser temporal coverage per task.
4. **The max_model_len used by the sibling container (6144)** is different from what the first pass ran on the pod (8192). Investigate whether the first-pass frame count was actually ~33 or ~45-60 — if it was 45-60, the effective FPS was more like 0.75-1.0 and the capability-ceiling gap shrinks.

**Verdict**: ⚠️ Proceed with the capability-ceiling study but **rewrite H1's mechanism description**. Don't bother setting `--media-io-kwargs '{"video": {"fps": 2}}'` — it's redundant. The only thing that needs to change for Molmo 2 in pass 2 is the chunk duration (60s → 15s).

### Bonus finding for the study page's caveat 3

The vision resolution for Molmo 2's video mode is **378×378**, not 384×384. The caveat-3 inference about SigLIP 2 pixel arithmetic still stands, but the numbers are:

- 1920×1080 screen → 378×378 patch: 1920/378 = **5.08× linear downscale** (not 5.0)
- 12pt UI text (~16px at 1080p) → 16/5.08 = **~3.15 pixels** per character width
- Still sub-legible for small UI, finding unchanged, numbers tightened

### Back-calculation check on first-pass prompt_tokens

The first-pass `molmo2-8b-full.parquet` shows `prompt_tokens` around 3012 consistently (from the committed results CSV). Subtract ~200 text prompt tokens → 2812 video tokens / 81 tok/frame = **~35 frames**. Nearly identical to the 33-frame count the laptop container just produced at `max_model_len=6144`. So the first-pass pod runs (at `max_model_len=8192`) **did not gain meaningful frames from the extra 2048 tokens** — meaning the binding cap is NOT `max_model_len / 81`. There's a second cap at ~33-35 frames that's coming from somewhere else (Molmo 2's video processor default or vLLM's Molmo 2 runner logic).

### Follow-up test attempted on laptop — failed with OOM

Tried to spin up a separate container at `max_model_len=12288` with `--media-io-kwargs '{"video": {"num_frames": 120}}'` and `--gpu-memory-utilization 0.88` on the 4090 to probe whether bumping the frame budget via the media_io_kwargs override breaks the cap. Container crashed during startup (not enough VRAM headroom — Molmo 2-8B weights + 12k KV cache at 0.88 util was too tight for 24 GB). Could retry on laptop with:

- Molmo 2-4B instead of 8B (smaller weights → more KV room)
- Lower `gpu_memory_utilization` (e.g. 0.80) to give more headroom
- Or accept that this test needs H100 and defer until the pod spins up again

**Net open question for H1**: is the ~33-frame cap from `max_model_len` (solvable by bumping) or from a hardcoded Molmo 2 processor default (unsolvable by flags)? This is the key H1 mechanism resolution and should be the first thing tested on the next H100 pod.

**H100 test protocol** (when a pod is available):

```bash
# Serve Molmo 2-8B with aggressive frame budget
vllm serve allenai/Molmo2-8B \
    --port 8000 --host 0.0.0.0 --dtype auto \
    --max-model-len 24576 --max-num-batched-tokens 24576 \
    --gpu-memory-utilization 0.95 \
    --limit-mm-per-prompt '{"image": 4, "video": 1}' \
    --media-io-kwargs '{"video": {"num_frames": 120}}' \
    --allowed-local-media-path /workspace \
    --trust-remote-code --enforce-eager
```

Send one of our saved 60s chunks and inspect `prompt_tokens`:

- If ~9800-10000 tokens → **120 frames were rendered**. Cap was max_model_len / internal constant. H1a confirmed: the capability-ceiling run on H100 doesn't need to re-chunk; just bump the flags. Keep the same 48-chunk manifest.
- If ~3000-3500 tokens → **still ~35 frames**. Hardcoded cap exists. Fall back to H1b: 15s re-chunking is the only path.
- If something in between → partial success, document the new cap and adjust accordingly.

This is a ~10-minute test on any H100. Must run before committing pod time to the full capability-ceiling study.

### 2026-04-11 post-execution addendum — H1a confirmed on fresh H100, mechanism correction

**The H100 probe test executed on 2026-04-11 during the capability-ceiling pass 2 run.** Results:

**Molmo 2-8B served with the aggressive flags** (`--max-model-len 24576 --max-num-batched-tokens 24576 --gpu-memory-utilization 0.95 --limit-mm-per-prompt '{"image": 4, "video": 1}' --media-io-kwargs '{"video": {"num_frames": 120}}' --enforce-eager`):

| Chunk | Duration | `prompt_tokens` | Implied frames (~81 tok/frame) | Effective FPS |
|---|---|---|---|---|
| psai task 1 chunk 0 (BROWSER) | 60.0s | **10676** | ~130 | **2.16** ✓ |
| psai task ? chunk ? (COMPUTER) | 23.1s | 10645 | ~130 | 5.63 |

**H1a is confirmed.** At `max_model_len=24576` with `num_frames=120` override, Molmo 2 renders roughly **130 frames per call regardless of clip duration**, a 3.5× bandwidth increase vs the first-pass ~35 frames at `max_model_len=8192`. The num_frames override IS honored when max_model_len is large enough to hold the result.

**Mechanism correction to the earlier runbook claim**: the laptop's ~33-frame cap at `max_model_len=6144` was NOT a hardcoded Molmo 2 processor default, and the first-pass ~35-frame count at `max_model_len=8192` was NOT a "second cap below max_model_len". Both observations were just `max_model_len / ~180 tokens_per_frame_with_metadata`:

- Laptop 6144 / 180 ≈ 34 frames ✓ (observed 33)
- First pass 8192 / 180 ≈ 46 frames (observed 35; some discrepancy from text + output reservations)
- Pod ceiling 24576 / 180 ≈ 136 frames ✓ (observed ~130)

**The real constant is ~180 tokens per frame (81 vision tokens after SigLIP 2 pool + ~100 tokens of frame-level metadata / boundary tokens / reservations).** Frame count scales linearly with max_model_len. **This collapses the earlier H1a/H1b distinction into a single path: just bump max_model_len and num_frames together, no re-chunking required.** The capability-ceiling study used this path and reused the first-pass 48-chunk manifest unchanged.

**However**: despite H1a confirming mechanically that Molmo 2 can see 3.5× more frames per call, the **capability-ceiling run's Molmo 2 overall score only moved +0.033** (2.016 → 2.049). The extra frames did not improve text_reading (1.87 → 1.62, got WORSE), action_accuracy (+0.003, flat), or hallucination_absence (1.21 → 1.05, slightly worse). Only task_understanding improved (+1.069), and that was driven by the forensic_v3 prompt's structure, not the frame budget. **Conclusion**: Molmo 2's failure on computer-use video is NOT a frame-sampling problem. It's a vision-tower-resolution + training-distribution problem that more frames cannot fix. See the [capability-ceiling study's Findings section](../studies/vlm-computer-use-capability-ceiling.md#per-hypothesis-post-mortem) for the full analysis.

### 2026-04-11 addendum — MEDIA_RESOLUTION_HIGH is video-blocked on Gemini 2.5

**Discovered during the capability-ceiling pass 2 Gemini dryrun**, not in this runbook's original scope but worth logging here for future reference:

```python
resp = client.models.generate_content(
    model="gemini-2.5-flash",   # and gemini-2.5-pro — both behave the same
    contents=[types.Part(inline_data=types.Blob(mime_type="video/mp4", data=video_bytes)),
              types.Part(text=prompt)],
    config=types.GenerateContentConfig(
        media_resolution="MEDIA_RESOLUTION_HIGH",
        ...
    ),
)
```

Returns `400 INVALID_ARGUMENT: "Unable to submit request because the model supports HIGH media resolution only for single images"`. **Both Flash and Pro affected on video**. `MEDIA_RESOLUTION_MEDIUM` (default) and `MEDIA_RESOLUTION_LOW` both work on video. `HIGH` is single-image only. This is an API-level restriction not documented on the Vertex AI media_resolution page. Propagated to [Gemini entity](../entities/gemini.md) token cost table and [capability-ceiling study Findings](../studies/vlm-computer-use-capability-ceiling.md#two-surprise-findings-worth-adding-to-the-wiki-independently) section "Finding A".

## Connections

- [VLM computer-use capability ceiling study](../studies/vlm-computer-use-capability-ceiling.md) — the study these verifications gate
- [VLM computer-use comparison (first pass)](../studies/vlm-computer-use-comparison.md) — the baseline that either remains trustworthy or needs a Gemma re-run pending verification 1
- [Molmo 2 entity](../entities/molmo-2.md) — source of the 2 FPS native default claim
- [Gemma 4 entity](../entities/gemma-4.md) — source of the chat template requirement
- [Molmo 2 video preprocessor](../sources/molmo2-hf-card.md) — HF card documents video processor config
