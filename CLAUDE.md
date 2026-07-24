# Pillm — project guide

Pillm is a small, local, **web-searching LLM assistant** for a Raspberry Pi 4 (8 GB): a
quantized **Qwen2.5-3B-Instruct** GGUF runs under `llama.cpp`, wrapped in a tool-use agent
that emits `<tool_call>` for `web_search` / `fetch_url`. A Python loop runs those tools and
the model answers with `[n]` citations. FastAPI serves a streaming chat UI on the LAN (port
8000).

**This file is the repo-wide guide** (you are most often working on the **Mac**, where
development and fine-tuning happen). Two companion runbooks are written for Claude running
*on the Pi* — follow them there instead of this file:
- **`pi-claude.md`** — install / update / launch the server on the Pi (the deployment runbook).
- **`docs/mesh-setup.CLAUDE.md`** — set up the Meshtastic (Heltec V3) DM bridge on the Pi.

## The core idea (don't lose this)

The model is **not trained to know facts — it's trained to *use tools*.** Fresh facts come
from **SearXNG** at query time (a separate box at `http://SEARXNG-HOST:8080`, not on the
Pi). Fine-tuning only reinforces *behavior and format*: search when (and only when) fresh or
external facts are needed, emit clean `<tool_call>` JSON, cite `[n]`. So:
- To teach a **new fact** the model should just *know*: add a domain note to the
  `SYSTEM_PROMPT` in `src/pillm/prompts.py` (works immediately at inference, no retrain).
- To teach or harden a **behavior** (e.g. "search for prices, but answer 'what X is'
  directly"): add cases to `train/make_dataset.py` and retrain.
- Precedent for the concept-vs-search split: the **trading-card grading** and **Hytale**
  domain notes in `prompts.py` (stable concepts answered directly; changing details searched).

## Two environments

| | Mac (this repo) | Pi (deploy target) |
|---|---|---|
| Role | develop, fine-tune, build the GGUF | serve the model + agent + UI |
| Model training | MLX LoRA (Apple Silicon) → fuse → convert to GGUF | **never trains** — serve only |
| llama.cpp | may be uncompiled | `llama-cpp-python` compiled from source (10–20 min) |
| System python | `python3` (no `python` alias) | `python` / `python3` |

## Guardrails (apply everywhere — read before changing files)

- **⚠️ Four files are hand-edited on the Pi and the Pi is their source of truth:**
  `src/pillm/server.py`, `src/pillm/agent.py`, `web/index.html`, `deploy/pillm.service`.
  These carry the Pi's **client-disconnect cancellation** fix (`agent.run()` takes an
  optional `should_stop` callback; the server runs the agent in a worker thread + queue and
  cancels a blocking llama.cpp gen when the client disconnects) and the UI **screen wake
  lock**. The repo was reconciled to match the Pi — keep it that way. When deploying an
  update to the Pi, **never bulk `rsync`/tarball** (that would clobber these); copy only the
  files below.
- **Deploy surgically:** the only files that go Mac → Pi on an update are
  **`models/pillm-3b-q4_k_m.gguf`** (the fine-tuned model) and **`src/pillm/prompts.py`**
  (the system prompt). Copy them individually (scp / SD card); never `git pull` on the Pi
  (it would risk the four files above).
- **Do NOT run `scripts/download_model.sh` casually** — it fetches the *stock* base model,
  losing the fine-tune. It's a last-resort fallback and refuses to overwrite an existing
  `models/pillm-3b-q4_k_m.gguf` unless `FORCE=1`.
- **Do NOT change `config.yaml`'s `model.path`.** The deployed filename differs on purpose;
  `.env`'s `PILLM_MODEL_PATH=models/pillm-3b-q4_k_m.gguf` overrides it. Fix env, not config.
- The Pi is **CPU-only** — keep `model.n_gpu_layers: 0`.

## Repo layout

```
config.yaml              model/agent/search settings (env vars override; see below)
.env                     PILLM_MODEL_PATH, PILLM_SEARXNG_URL, PILLM_THREADS, HOST, PORT
src/pillm/
  config.py              config loading (warns on unknown keys; HOST/PORT/PILLM_* env override)
  prompts.py             SYSTEM_PROMPT, tool schema, ChatML builder  ← deployed to Pi
  llm.py                 llama.cpp streaming wrapper
  tools.py               web_search (SearXNG JSON) + fetch_url (httpx + trafilatura)
  agent.py               tool-use loop; run(..., should_stop=?)      ← Pi source of truth
  server.py              FastAPI + SSE; cancels on client disconnect  ← Pi source of truth
web/index.html           streaming chat UI; holds a screen wake lock  ← Pi source of truth
scripts/                 cli.py (quick test), run.sh, download_model.sh, mesh_bridge.py
deploy/                  pillm.service (← Pi truth), pillm-mesh.service
train/                   make_dataset.py, lora_train.sh, fuse.sh, to_gguf.sh  (Mac only)
docs/                    meshtastic-bridge.md (design), mesh-setup.CLAUDE.md (Pi runbook)
pi-claude.md             the Pi deployment/update runbook (was CLAUDE.md)
```

## Dev workflows (on the Mac)

**Quick test the agent** (no server):
```bash
PYTHONPATH=src PILLM_MODEL_PATH=models/pillm-3b-q4_k_m.gguf python3 scripts/cli.py
```
Check three behaviors: timeless ("what is 12 times 8?") answers **without** searching;
current fact ("latest Python version?") emits `web_search` + `[1]`; a grading/Hytale
*concept* answers directly, a *price/detail* searches.

**Run the web UI:** `bash scripts/run.sh` → open `http://<host>:8000`.

**Fine-tune** (MLX LoRA → fuse → GGUF; regenerates `models/pillm-3b-q4_k_m.gguf`):
```bash
pip install -r requirements-train.txt
bash train/lora_train.sh   # build dataset (make_dataset.py) + LoRA → train/adapters/
bash train/fuse.sh         # merge adapters → train/fused/ (needs full HF snapshot; script fetches it)
bash train/to_gguf.sh      # convert + quantize → models/pillm-3b-q4_k_m.gguf (needs cmake)
```
- The dataset (`train/make_dataset.py`, ~184 examples across categories incl. grading + Hytale)
  imports `SYSTEM_PROMPT` from `src/pillm/prompts.py` so training matches inference byte-for-byte.
- **Pick a checkpoint by BEHAVIOR, not val loss** — the search-vs-direct decision is the
  thing that matters (a low-val-loss checkpoint once searched for "12×8"). See the note in
  `train/lora_train.sh`.

**Deploy an update to the Pi** (surgical — per guardrails):
```bash
scp src/pillm/prompts.py            pi@<pi-ip>:~/pillm/src/pillm/prompts.py   # prompt change
scp models/pillm-3b-q4_k_m.gguf     pi@<pi-ip>:~/pillm/models/                # new fine-tune
# then on the Pi:  sudo systemctl restart pillm   (or Ctrl-C + bash scripts/run.sh)
```
A `prompts.py` change takes effect immediately on restart (no retrain). A new search
*reflex* needs a retrain + the new `.gguf`.

## Config & env

`config.yaml` holds `model.*`, `agent.max_steps`, `search.*`, `server.host/port`. Env vars
override the file: **`PILLM_MODEL_PATH`**, **`PILLM_SEARXNG_URL`**, **`PILLM_THREADS`**, and
`HOST`/`PORT`. `scripts/run.sh` auto-loads `.env`. SearXNG must expose JSON
(`formats: [html, json]` in its `settings.yml`).

## Git

Private repo **`Noperjr/pillm`** (`origin`). Model blobs (`*.gguf`, `*.safetensors`),
`llama.cpp/`, `.venv/`, `.env`, and `train/{adapters,fused,data,logs}` are gitignored — keep
them out of commits. Branch off `main` and commit only when the user asks.

## Meshtastic DM bridge (optional add-on)

A **separate process** (`scripts/mesh_bridge.py`) lets a Heltec V3 LoRa node DM the Pi:
message → Pillm thinks → chunked answer DM'd back. It POSTs to the running server's `/chat`
SSE endpoint, so it uses **one model instance** and touches **none** of the hand-edited
files. Design: `docs/meshtastic-bridge.md`. Pi setup: `docs/mesh-setup.CLAUDE.md`. Config is
env-only (`PILLM_MESH_*`) — do **not** add a `mesh:` block to `config.yaml`.
