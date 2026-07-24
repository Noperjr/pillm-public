#!/usr/bin/env bash
# Step 3 (Mac): convert the fused HF model to a quantized GGUF for the Pi.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d llama.cpp ]; then
  git clone --depth 1 https://github.com/ggerganov/llama.cpp
fi

pip install -r llama.cpp/requirements.txt

# mlx_lm.fuse writes `extra_special_tokens` as a LIST in tokenizer_config.json,
# but transformers (used by convert_hf_to_gguf.py) expects a dict and crashes on
# it. The special tokens are already in tokenizer.json, so just drop the field.
python - <<'PY'
import json, pathlib
p = pathlib.Path("train/fused/tokenizer_config.json")
cfg = json.loads(p.read_text())
if cfg.pop("extra_special_tokens", None) is not None:
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print("[to_gguf] stripped extra_special_tokens from tokenizer_config.json")
PY

# HF -> GGUF (f16), then quantize to Q4_K_M.
python llama.cpp/convert_hf_to_gguf.py train/fused \
  --outfile models/pillm-3b-f16.gguf --outtype f16

cmake -S llama.cpp -B llama.cpp/build -DGGML_NATIVE=OFF >/dev/null
cmake --build llama.cpp/build --target llama-quantize -j >/dev/null

./llama.cpp/build/bin/llama-quantize \
  models/pillm-3b-f16.gguf models/pillm-3b-q4_k_m.gguf Q4_K_M

echo "Deploy model ready: models/pillm-3b-q4_k_m.gguf"
echo "Copy it to the Pi and set PILLM_MODEL_PATH=models/pillm-3b-q4_k_m.gguf"
