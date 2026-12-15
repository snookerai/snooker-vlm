# snooker-vlm

Supervised fine-tuning (SFT) and reinforcement learning (RL) recipes from **SnookerBench: From Visual Perception to Physical Prediction**. The model sees one pre-strike broadcast frame and the ball on, and predicts the cue-ball route as ordered key points.

[Project page](https://snookerai.github.io/snookerbench/) · [Paper](https://arxiv.org/abs/XXXX.XXXXX) · [Dataset (ModelScope)](https://modelscope.cn/datasets/snookerai/SnookerBench) · [Benchmark code](https://github.com/snookerai/snookerbench)

This repository contains only the training side. The data pipeline, the image-rebuild tool, the benchmark and its scorer are in [snookerbench](https://github.com/snookerai/snookerbench).

## Task contract

Input: one pre-strike image and the ball on (`red`, `yellow`, …, `black`). Output, after native thinking:

```text
<answer>{"points": [[x1,y1],[x2,y2],...], "point_types": ["start","first_contact",...,"stop"]}</answer>
```

- Coordinates are in the full image, scaled to 0–1000 on each axis.
- `P1` (`start`) is the cue-ball centre before the shot.
- `P2` (`first_contact`) is the cue-ball centre when it first touches the object ball.
- Interior points are typed `cushion`, `ball_contact` or `turn`, and the last point is `stop`.
- `snooker_vlm/protocol.py` and `snooker_vlm/geometry.py` define the parser and route geometry. Training, rewards and offline checks all use these two files.

## Layout

```text
snooker_vlm/
  protocol.py, geometry.py    answer contract, route resampling, discrete Fréchet
  fixed8.py, fixed8_cot.py    eight-slot output variant (padding, CoT conversion)
  data/
    prepare_release.py        public dataset -> point SFT / CoT SFT parquet, RL rows
    prepare_sft.py            original exporter from the internal release (provenance)
    prepare_fixed8.py         eight-slot RL export
    prepare_sft_fixed8.py     eight-slot SFT parquet
    sft_dataset.py            native-template SFT with exact prompt masking and mRoPE
    rl_dataset.py             RL dataset: validates rows, swaps in the frozen prompt
    sharegpt/                 vendored ShareGPT/vision loader (from XPoints, unchanged)
  rewards/
    __init__.py               verl entry: compute_score(data_source, ...)
    route.py                  v1 reward and dispatcher on the config's `version`
    v2026MMDD_NN.py           each historical reward, unchanged
    common.py, repetition.py  answer/thinking parsing, n-gram repetition penalty
  train/
    sft.py                    verl SFTTrainer + LoRA adapter checkpoints
    rl.py                     verl PPO trainer + recipe merge (GRPO advantages, GSPO loss)
  patch/                      Qwen3.5/3.8 vision Conv3d replacements the vendored verl applies
  tools/                      LoRA merge, SFT preflight, thinking probes
  offline_eval.py             quick distance summary; the benchmark scorer lives in snookerbench
configs/
  sft/   rl/   rewards/   prompts/
third_party/verl_pkg/         the exact verl fork every run used (one import-path edit, see its README)
env/pro6000/                  pinned lock (250 packages), CUDA 12.8 toolchain, setup_env.sh
scripts/train_sft.sh, scripts/train_rl.sh
docs/checkpoints.md           the 12 released checkpoints, their recipes and test status
docs/reproduction.md          what was re-run on 2026-12-11 and what matched
```

## Recipes and the paper

Every file in `configs/rl` and `configs/sft` was exported from the resolved configuration of the archived run. Only machine paths were replaced with `${oc.env:...}` variables. Rewards and prompts are the exact snapshots each run used.

| Paper row | SFT recipe → RL recipe | Init weights | Checkpoint |
|---|---|---|---|
| Point SFT (6,398 strokes) | `sft/point_sft_27b` | Qwen3.8-27B | step 398 |
| Expert CoT SFT (3,283 strokes) | `sft/expert_cot_sft_27b` | Qwen3.8-27B | step 204 |
| Direct RL, 27B / 9B | `rl/direct_27b_v1`, `rl/direct_9b_v1` | base model | 300 / 370 |
| Point-SFT RL (stationary penalty) | `rl/point_sft_anticollapse_20261109_01` | merged point SFT | 200 |
| Expert + RL | `rl/expert_rl_20261109_01` then `_continue` | merged expert SFT | 399, 500 |
| Expert + post-contact MSE RL | `rl/expert_postmse_20261110_01` | merged expert SFT | 100 |
| **Expert + motion/count RL** | `rl/expert_motion_count_20261110_04` | merged expert SFT | 600 |
| Eight-slot SFT + RL | `sft/fixed8_trajectory_sft_27b` → `rl/fixed8_20261112_01` | merged eight-slot SFT | 200 → 450 |
| Eight-slot CoT SFT | `sft/fixed8_cot_sft_27b` | Qwen3.8-27B | 306 |
| 9B matched point SFT | `sft/point_sft_9b` | Qwen3.5-9B | final |

`rl/point_sft_postmse_20261110_01` and `rl/point_sft_gap_20261110_03` are point-SFT runs that the paper does not report. `rewards/expert_20261110_02_stopped.yaml` is the reward of a run stopped after 29 steps; the tests still use it.

The supplement (Section H) explains why these runs are not single-variable ablations. They differ in initialization, reward, output contract and duration.

## Usage

The environment is pinned for RTX PRO 6000 (Blackwell, SM120) nodes: Python 3.11, torch 2.10.0, transformers 5.5.4, vLLM 0.19.1 and flash-attn 2.8.3.post2 built from source. Inside a container with Miniconda at `/opt/miniconda3`:

```bash
bash env/pro6000/setup_env.sh          # ~45 min; builds /opt/miniconda3/envs/snooker-vlm
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate /opt/miniconda3/envs/snooker-vlm
```

**Data.** Download the [SnookerBench dataset](https://modelscope.cn/datasets/snookerai/SnookerBench) and rebuild its images from your own copies of the broadcasts with `snookerbench-rebuild-images` (see the snookerbench README). The images go to `images/` inside the dataset folder. Then convert the dataset into the inputs of each recipe:

```bash
python -m snooker_vlm.data.prepare_release sft-point --dataset /data/SnookerBench \
  --prompt configs/prompts/sft_point.txt --output /data/sft/point      # 6,398 strokes, answer only
python -m snooker_vlm.data.prepare_release sft-cot --dataset /data/SnookerBench --output /data/sft/cot   # 3,283 strokes with rationales
python -m snooker_vlm.data.prepare_release rl --dataset /data/SnookerBench --output /data/rl            # RL rows (TRAIN_FILE)
```

The SFT messages and labels are the same as in the exports used for the paper. `prepare_sft`, `prepare_fixed8` and `prepare_sft_fixed8` are the original exporters; they read the internal release layout and are kept for provenance.

**SFT.**

```bash
MODEL_PATH=/weights/Qwen3.8-27B DATA_DIR=/data/sft/point OUTPUT_DIR=/runs/point-sft \
  bash scripts/train_sft.sh point_sft_27b
python -m snooker_vlm.tools.merge_lora --base /weights/Qwen3.8-27B \
  --adapter /runs/point-sft/global_step_398/adapter --step 398 --output /weights/point-sft-merged
```

For the expert CoT recipe use `DATA_DIR=/data/sft/cot` and `expert_cot_sft_27b`.

**RL.** Start from merged weights:

```bash
MODEL_PATH=/weights/expert-sft-merged TRAIN_FILE=/data/rl/data.jsonl \
OUTPUT_DIR=/runs/motion-count bash scripts/train_rl.sh expert_motion_count_20261110_04
```

The script exports the recipe, reward config and prompt to the Ray workers and copies all three into `OUTPUT_DIR`. Hydra overrides can follow the recipe name, e.g. `trainer.n_gpus_per_node=4`. The recipes assume one node with 8 accelerators and rollout tensor parallelism of 4.

**Evaluate.** Generate `predictions.jsonl` on the 256 test strokes and score it with `snookerbench-score`. `snooker_vlm.offline_eval` prints raw distance summaries only.

## Released weights

| Model | Paper row | Weights | Link |
|---|---|---|---|
| `sft-trajectory-v2-step398` | Point SFT | LoRA adapter for Qwen3.8-27B (0.47 GB) | [ModelScope](https://modelscope.cn/models/snookerai/SnookerBench-PointSFT-27B) |
| `rl-qwen38-27b-direct-step300` | Direct RL | full merged weights, fp32 (about 109 GB) | [ModelScope](https://modelscope.cn/models/snookerai/SnookerBench-DirectRL-27B) |

Both are CC BY-NC 4.0. The base model's own licence also applies. `docs/checkpoints.md` maps every trained model in the paper to its recipe.

## Environment

There are two recorded environments:

| | Paper training runs (2026-11, PPU cluster) | Re-runs and evaluation (Pro6000, `env/pro6000`) |
|---|---|---|
| Python | 3.12.3 | 3.11 |
| torch | 2.9.0 | 2.10.0 (CUDA 12.8, SM120) |
| transformers | 5.5.4 | 5.5.4 |
| vLLM | 0.18.0 (vendor PPU build) | 0.19.1 |
| peft | 0.12.0 | 0.18.1 |
| ray | 2.55.1 | 2.60.0 |
| flash-attn | 2.7.4.post1 | 2.8.3.post2 (source build) |
| verl | XPoints fork 0.8.0.dev | the same fork, vendored in `third_party/verl_pkg` |

The vendor build of the PPU stack is not public, so new runs use the Pro6000 lock. For both stacks, the verl code, rewards, prompts and recipes are byte-identical to the archived runs (`third_party/verl_pkg/README.md` lists the one import-path edit). The SFT loader is the latest archived version. In answer-only mode its loss mask is unchanged; it adds the thinking mode used by expert-CoT and eight-slot CoT SFT.

## License

MIT, except the vendored verl fork, the ShareGPT loader, the repetition helper and the vision patches, which keep Apache-2.0. See `THIRD_PARTY_NOTICES.md`. Model weights are released under CC BY-NC 4.0, and use of the Qwen base models also follows their own licences.
