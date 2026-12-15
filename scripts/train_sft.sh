#!/usr/bin/env bash
# LoRA SFT with one of configs/sft/*.yaml on a single node.
#
#   MODEL_PATH=/weights/Qwen3.8-27B DATA_DIR=/data/sft/point OUTPUT_DIR=/runs/point-sft \
#   bash scripts/train_sft.sh point_sft_27b
#
# DATA_DIR must contain train.parquet written by snooker_vlm.data.prepare_release
# (or the original prepare_sft
# / prepare_sft_fixed8). NPROC defaults to 8 devices.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${1:?usage: train_sft.sh <recipe>}"
RECIPE="$ROOT/configs/sft/$NAME.yaml"
[[ -f "$RECIPE" ]] || { echo "No recipe $RECIPE" >&2; exit 1; }
: "${MODEL_PATH:?set MODEL_PATH to the base model}"
: "${DATA_DIR:?set DATA_DIR to the folder with train.parquet}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"

cd "$ROOT"
exec torchrun --standalone --nproc_per_node="${NPROC:-8}" -m snooker_vlm.train.sft \
  --config "$RECIPE" --model "$MODEL_PATH" --data "$DATA_DIR" --output "$OUTPUT_DIR"
