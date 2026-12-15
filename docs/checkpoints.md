# Checkpoints

Two checkpoints are released under CC BY-NC 4.0:

- Point SFT (`sft-trajectory-v2-step398`): [SnookerBench-PointSFT-27B](https://modelscope.cn/models/snookerai/SnookerBench-PointSFT-27B), a LoRA adapter for Qwen3.8-27B.
- Direct RL (`rl-qwen38-27b-direct-step300`): [SnookerBench-DirectRL-27B](https://modelscope.cn/models/snookerai/SnookerBench-DirectRL-27B), full merged weights in fp32.

## Paper rows and recipes

Each trained model in the paper, the recipe in `configs/` that produced it, and its test-split result (P2 MAE in pixels / Fréchet distance / Cond Pass).

| Model id | Paper row | Recipe | Paper result (P2 MAE / Fréchet / Cond Pass) |
| --- | --- | --- | --- |
| `sft-trajectory-v2-step398` | Point SFT | `configs/sft/point_sft_27b` | 30.4 / 278.9 / 59 of 196 |
| `sft-cot-r004-step204` | Expert SFT | `configs/sft/expert_cot_sft_27b` | 37.7 / 305.1 / 31 of 173 |
| `sft-fixed8-trajectory-step200` | Eight-slot SFT | `configs/sft/fixed8_trajectory_sft_27b` | 38.5 / 277.5 / 23 of 177 |
| `sft-fixed8-cot-step306` | not in the paper | `configs/sft/fixed8_cot_sft_27b` | — |
| `rl-qwen38-27b-direct-step300` | Direct RL | `configs/rl/direct_27b_v1` | 27.9 / 260.9 / 33 of 189 |
| `rl-qwen35-9b-step370` | not in the trained table | `configs/rl/direct_9b_v1` | — |
| `rl-sft398-anticollapse-20261109_01-step200` | Point SFT + RL | `configs/rl/point_sft_anticollapse_20261109_01` | 45.2 / 262.5 / 38 of 158 |
| `rl-cot-20261109_01-step399` | Expert + RL (399) | `configs/rl/expert_rl_20261109_01` | 43.1 / 256.4 / 7 of 93 |
| `rl-cot-20261109_01-step500` | Expert + RL (500) | `configs/rl/expert_rl_20261109_01_continue` | 46.8 / 252.5 / 5 of 91 |
| `rl-post-mse-20261110_01-step100` | Expert + post-contact MSE RL | `configs/rl/expert_postmse_20261110_01` | 41.4 / 276.1 / 25 of 168 |
| `rl-motion-count-20261110_04-step600` | **Expert + motion/count RL** | `configs/rl/expert_motion_count_20261110_04` | 32.5 / 252.9 / 45 of 188 |
| `rl-fixed8-20261112_01-step450` | Eight-slot SFT + RL | `configs/rl/fixed8_20261112_01` | 41.1 / 261.6 / 0 of 162 |

The CoT RL continuation is one curve: global steps 1–399, then 400–540.

## Download

```bash
pip install modelscope
modelscope download --model snookerai/SnookerBench-PointSFT-27B --local_dir weights/point-sft
modelscope download --model snookerai/SnookerBench-DirectRL-27B --local_dir weights/direct-rl
```
