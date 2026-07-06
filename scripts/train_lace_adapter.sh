#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BASE_MODEL="${BASE_MODEL:-$REPO_ROOT/ft_sd_celeba}"
CLIP_ENCODER="${CLIP_ENCODER:-$REPO_ROOT/ip_adapter/models/image_encoder}"
DINO_ENCODER="${DINO_ENCODER:-$REPO_ROOT/dinov2}"
DATA_JSON="${DATA_JSON:-$REPO_ROOT/dataset/CelebA/train/image/metadata.jsonl}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/dataset/CelebA/train/image}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/lace_adapter}"

MIXED_PRECISION="${MIXED_PRECISION:-fp16}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-100}"
NUM_TOKENS="${NUM_TOKENS:-257}"
RESOLUTION="${RESOLUTION:-512}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
SAVE_STEPS="${SAVE_STEPS:-5000}"
T_DROP_RATE="${T_DROP_RATE:-0.05}"
I_DROP_RATE="${I_DROP_RATE:-0.05}"
TI_DROP_RATE="${TI_DROP_RATE:-0.05}"
SEED="${SEED:-42}"

cmd=(
  accelerate launch --mixed_precision "$MIXED_PRECISION" "$REPO_ROOT/dip_adapter.py"
  --pretrained_model_name_or_path "$BASE_MODEL"
  --clip_encoder_path "$CLIP_ENCODER"
  --dino_encoder_path "$DINO_ENCODER"
  --data_json_file "$DATA_JSON"
  --data_root_path "$DATA_ROOT"
  --num_train_epochs "$NUM_TRAIN_EPOCHS"
  --num_tokens "$NUM_TOKENS"
  --mixed_precision "$MIXED_PRECISION"
  --resolution "$RESOLUTION"
  --train_batch_size "$TRAIN_BATCH_SIZE"
  --dataloader_num_workers "$DATALOADER_NUM_WORKERS"
  --learning_rate "$LEARNING_RATE"
  --weight_decay "$WEIGHT_DECAY"
  --output_dir "$OUTPUT_DIR"
  --save_steps "$SAVE_STEPS"
  --t_drop_rate "$T_DROP_RATE"
  --i_drop_rate "$I_DROP_RATE"
  --ti_drop_rate "$TI_DROP_RATE"
  --seed "$SEED"
)

if [[ -n "${PRETRAINED_IP_ADAPTER:-}" ]]; then
  cmd+=(--pretrained_ip_adapter_path "$PRETRAINED_IP_ADAPTER")
fi

"${cmd[@]}"
