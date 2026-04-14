# Smol2Operator + Connector MLP + QLoRA Research (2026-04-13)

Raw research notes from three parallel agents. Key findings already ingested into
wiki/studies/future-directions.md (Options 2, 4, 6). This file preserves the full
detail for reference.

## Key numbers for planning

- Smol2Operator Phase 1: 459K examples, 2 epochs, LR 2e-5, single GPU, 0.47% → 41.27% ScreenSpot-V2
- Smol2Operator Phase 2: 784K examples, 2 epochs, Phase 1 → 61.71% ScreenSpot-V2
- LLaVA-1.5 connector Stage 1: 558K image-captions, 3.5h on 8×A100 (7B), ~$26
- LLaVA-1.5 connector Stage 2: 665K instruction data, full pipeline ~1 day on 8×A100
- QLoRA Qwen2.5-VL-7B: ~38 GB VRAM on H100, r=16, LR 2e-4 (LM) / 2e-5 (vision)
- Encoder swap precedent: FastVLM (Apple CVPR 2025), "Do VLMs Need ViTs?" (2026), BRAVE (EPFL 2024)
- Best tooling: xtuner (encoder swap), 2U1/Qwen-VL-Series-Finetune (QLoRA), TRL SFTTrainer (Smol2Operator)
