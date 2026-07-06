#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PRETRAINED_MODEL="${PRETRAINED_MODEL:-stabilityai/stable-diffusion-2-1-base}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/dataset/CelebA/train/image}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/domain_sd}"

MIXED_PRECISION="${MIXED_PRECISION:-fp16}"
RESOLUTION="${RESOLUTION:-512}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-200000}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-100000}"
SEED="${SEED:-42}"

accelerate launch --mixed_precision "$MIXED_PRECISION" "$REPO_ROOT/train.py" \
  --pretrained_model_name_or_path "$PRETRAINED_MODEL" \
  --train_data_dir "$DATA_ROOT" \
  --use_ema \
  --checkpointing_steps "$CHECKPOINTING_STEPS" \
  --resolution "$RESOLUTION" \
  --random_flip \
  --train_batch_size "$TRAIN_BATCH_SIZE" \
  --mixed_precision "$MIXED_PRECISION" \
  --max_train_steps "$MAX_TRAIN_STEPS" \
  --learning_rate "$LEARNING_RATE" \
  --max_grad_norm 1 \
  --lr_scheduler "constant" \
  --lr_warmup_steps 0 \
  --output_dir "$OUTPUT_DIR" \
  --seed "$SEED" \
  --enable_xformers_memory_efficient_attention
