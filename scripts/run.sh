#!/usr/bin/env bash
# Start the Pillm web server.
set -euo pipefail
cd "$(dirname "$0")/.."

# Load .env if present.
[ -f .env ] && set -a && . ./.env && set +a

export PYTHONPATH="src:${PYTHONPATH:-}"
# Some images ship only `python3` (no `python` alias).
PY="$(command -v python || command -v python3)"
exec "$PY" -m uvicorn pillm.server:app \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
