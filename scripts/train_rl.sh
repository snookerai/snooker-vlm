#!/usr/bin/env bash
# Launch one frozen RL recipe from configs/rl.
#
#   MODEL_PATH=/weights/expert-sft-merged TRAIN_FILE=/data/qualifying/train/data.jsonl \
#   OUTPUT_DIR=/runs/motion-count bash scripts/train_rl.sh expert_motion_count_20261110_04
#
# The recipe name selects configs/rl/<name>.yaml and configs/rewards/<name>.yaml.
# The prompt is read from the recipe header unless SNOOKER_PROMPT_FILE is set.
# Extra arguments are passed to hydra as overrides (e.g. trainer.n_gpus_per_node=4).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${1:?usage: train_rl.sh <recipe> [hydra overrides...]}"
shift

RECIPE="$ROOT/configs/rl/$NAME.yaml"
[[ -f "$RECIPE" ]] || { echo "No recipe $RECIPE" >&2; exit 1; }
: "${MODEL_PATH:?set MODEL_PATH to the initial weights (base, merged SFT or merged expert SFT)}"
: "${TRAIN_FILE:?set TRAIN_FILE to the exported train/data.jsonl}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"

PROMPT_FROM_HEADER="$(grep -oE 'configs/prompts/[A-Za-z0-9_]+\.txt' "$RECIPE" | head -1)"
export SNOOKER_RL_CONFIG="$RECIPE"
export SNOOKER_REWARD_CONFIG="${SNOOKER_REWARD_CONFIG:-$ROOT/configs/rewards/$NAME.yaml}"
export SNOOKER_PROMPT_FILE="${SNOOKER_PROMPT_FILE:-$ROOT/$PROMPT_FROM_HEADER}"
export MODEL_PATH TRAIN_FILE OUTPUT_DIR
# Restrict verl to the FSDP backend so optional Megatron/MindSpeed imports are skipped.
export VERL_FSDP_ONLY=1

mkdir -p "$OUTPUT_DIR"
cp "$RECIPE" "$OUTPUT_DIR/recipe.yaml"
cp "$SNOOKER_REWARD_CONFIG" "$OUTPUT_DIR/reward_config.yaml"
cp "$SNOOKER_PROMPT_FILE" "$OUTPUT_DIR/prompt_template.txt"

cd "$ROOT"
exec python -m snooker_vlm.train.rl "$@"
