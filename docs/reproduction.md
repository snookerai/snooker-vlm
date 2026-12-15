# Reproduction checks

## 2026-12-11, one RTX PRO 6000 node

Run with the recorded Pro6000 environment (torch 2.10.0+cu128, transformers 5.5.4, vLLM 0.19.1, peft 0.18.1, flash-attn 2.8.3.post2, ray 2.60.0), with `PYTHONPATH=third_party/verl_pkg:.`:

| Check | Result |
|---|---|
| BF16 matmul and backward on GPU | finite gradients |
| Import of the vendored verl, `snooker_vlm.patch`, rewards and both training entry points | ok |
| `pytest tests` (snooker-vlm) | 75 passed |
| `pytest tests` (snookerbench) | 20 passed |
| `prepare_sft --native-release` on the 2026 WST v2 train split | 6398 strokes / 397 frames exported, 0 test overlap |
| 4-step LoRA SFT, Qwen3.5-9B, `point_sft_9b` with batch size 2 on one GPU | loss 1.114 → 1.036 → 1.047 → 0.979; adapter written |

This run found one bug, now fixed. On a single GPU, FSDP falls back to `NO_SHARD`, which cannot gather parameters with `offload_to_cpu=True`. `train/sft.py` now offloads only when there is more than one rank. The paper runs used 8 GPUs and never took this path.

RL was not re-run. Full-parameter GRPO on Qwen3.8-27B or Qwen3.5-9B needs a full 8-GPU node.

## Scorer against the paper

`snookerbench/docs/evaluation.md` describes this check. Re-scoring the frozen predictions of the five original models reproduces every headline number in the paper exactly:

- endpoint MAE and Acc@r;
- Chamfer and Fréchet distance;
- PhysicalFail, PredPass and Cond Pass;
- every per-stroke acceptance status, reason and feature.

## Environment rebuild

`env/pro6000/setup_env.sh` rebuilds the environment from the lock file into `/opt/miniconda3/envs/snooker-vlm`. On 2026-12-11 it ran from scratch on a 4-core CPU container (about 3.5 h, most of it compiling flash-attn). `pip freeze` then matched the lock package for package, and both test suites passed. The only `pip check` complaint it tolerates is verl declaring `numpy<2`. Packages listed as `name @ file://...` were built locally on the original machine and are skipped; conda's own `pip` is the only one.
