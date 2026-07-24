#!/usr/bin/env bash
# Download a ready-to-run quantized base model (no training needed to start).
set -euo pipefail
cd "$(dirname "$0")/.."

# Guardrail: this fetches the STOCK base model. If the fine-tuned model is
# already here, downloading the stock one is almost never what you want.
if [ -f models/pillm-3b-q4_k_m.gguf ] && [ "${FORCE:-0}" != "1" ]; then
  echo "The fine-tuned model models/pillm-3b-q4_k_m.gguf already exists." >&2
  echo "This script downloads the STOCK base model (no fine-tune)." >&2
  echo "If you really want it anyway, rerun with:  FORCE=1 bash scripts/download_model.sh" >&2
  exit 1
fi

pip install -U "huggingface_hub[cli]" >/dev/null
mkdir -p models

# Official Qwen2.5-3B-Instruct GGUF, Q4_K_M (~2 GB) — good balance for the Pi.
huggingface-cli download Qwen/Qwen2.5-3B-Instruct-GGUF \
  qwen2.5-3b-instruct-q4_k_m.gguf \
  --local-dir models

echo "Model ready: models/qwen2.5-3b-instruct-q4_k_m.gguf"
echo "Tip: for more speed on the Pi try the 1.5B model:"
echo "  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models"
