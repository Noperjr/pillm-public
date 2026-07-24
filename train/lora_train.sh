#!/usr/bin/env bash
# Step 1 (Mac): LoRA fine-tune Qwen2.5-3B-Instruct with MLX on Apple Silicon.
set -euo pipefail
cd "$(dirname "$0")/.."

# Build the dataset from the templates.
python train/make_dataset.py

# LoRA fine-tune. Iters are scaled to the dataset (~166 examples => ~166 iters
# per epoch at batch-size 1); 700 iters is ~4 epochs. Validation + a checkpoint
# every 100 steps.
#
# ⚠️ Pick the checkpoint by BEHAVIORAL eval, not val loss. Lesson from v2
# (2026-07): iter-100 had the best val loss (0.148) but made wrong
# search-vs-direct calls (searched for "12×8"); iter-300 (val 0.167) went
# 13/13. Test each checkpoint on: timeless question -> no search, current
# fact -> search, grading concept -> no search, grading price -> search.
#   --num-layers: how many transformer layers get LoRA adapters (more = stronger, slower)
mlx_lm.lora \
  --model Qwen/Qwen2.5-3B-Instruct \
  --train \
  --data train/data \
  --adapter-path train/adapters \
  --iters 700 \
  --batch-size 1 \
  --num-layers 8 \
  --max-seq-length 2048 \
  --learning-rate 1e-4 \
  --steps-per-report 25 \
  --steps-per-eval 100 \
  --save-every 100

echo "Adapters written to train/adapters/"
echo "Quick test:  mlx_lm.generate --model Qwen/Qwen2.5-3B-Instruct --adapter-path train/adapters --prompt 'What is the latest Python version?'"
