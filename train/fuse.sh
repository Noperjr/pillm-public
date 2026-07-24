#!/usr/bin/env bash
# Step 2 (Mac): merge the LoRA adapters back into a standalone HF model.
set -euo pipefail
cd "$(dirname "$0")/.."

# mlx_lm.fuse requires a COMPLETE HF snapshot (incl. README/LICENSE etc.) and
# fails with IncompleteSnapshotError on a partial cache. Complete it first.
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-3B-Instruct")
print("[fuse] HF snapshot complete")
PY

mlx_lm.fuse \
  --model Qwen/Qwen2.5-3B-Instruct \
  --adapter-path train/adapters \
  --save-path train/fused

echo "Fused model written to train/fused/ (Hugging Face format)."
