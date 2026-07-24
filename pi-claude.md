# Pillm — Raspberry Pi setup runbook

You are Claude Code running **on a Raspberry Pi 4 (8 GB, 64-bit Pi OS)**. Your job is to
install/update and launch **Pillm**, a local web-searching LLM assistant, using the
**fine-tuned model** that ships in this repo.

**First figure out which situation you're in:**
- **Pillm is already installed and running on this Pi** (the common case) — this Pi has
  hand-fixes applied directly to some files (see guardrails). You are most likely here to
  **update the model and/or prompt**, not reinstall. Jump to "Updating an existing install".
- **Fresh Pi with nothing set up** — follow "Setup steps" top to bottom.
- **Setting up the Meshtastic (Heltec V3) DM bridge** — that's a separate runbook:
  **`docs/mesh-setup.CLAUDE.md`**. It's a standalone process that only calls this server's
  HTTP API, so it needs none of the hand-edited files changed. Go there for that task.

Run the verification steps either way, and stop to report if a check fails.

## What Pillm is (context)

A small quantized LLM (`llama.cpp`) wrapped in a tool-use agent. The model emits
`<tool_call>` for `web_search` / `fetch_url`; a Python agent loop runs those tools and the
model answers with `[n]` citations. FastAPI serves a streaming chat UI on the LAN (port 8000).

- The model does **not** know fresh facts — it's fine-tuned to *use tools*. Current info
  comes from **SearXNG**, which runs on a **separate machine at `http://SEARXNG-HOST:8080`**
  (not on this Pi).
- Deploy model: **`models/pillm-3b-q4_k_m.gguf`** (~1.8 GB, Q4_K_M). This is the
  fine-tuned model — prefer it over the stock base model.
- The model is trained to understand **trading-card grading** (PSA/BGS/CGC use a 1-10
  scale, 10 = Gem Mint, never "PSA 100"): it explains what a grade means directly, and
  searches eBay sold listings / TCGplayer for prices (which change). The grading knowledge
  also lives in `src/pillm/prompts.py` (the system prompt), so that file matters for behavior.

## Guardrails — do NOT

- **⚠️ Do NOT overwrite this Pi's hand-edited files.** The user fixed bugs directly on this
  Pi in **`src/pillm/server.py`, `src/pillm/agent.py`, `web/index.html`, and
  `deploy/pillm.service`**. For those four files **the Pi is the source of truth** — the
  Mac repo's copies are stale. Never restore them from a tarball, `rsync`, or any Mac
  bundle. If an update bundle contains them, copy everything EXCEPT those four.
- **Do NOT run training** here (`train/*`). Fine-tuning happens on a Mac; the Pi only serves.
- **Do NOT overwrite `models/pillm-3b-q4_k_m.gguf`** or run `scripts/download_model.sh`
  unless the fine-tuned file is missing (that script fetches the *stock* base model, which
  loses the fine-tune — only use it as a last-resort fallback, and tell the user).
- **Do NOT change `config.yaml`'s `model.path`.** The fine-tuned filename differs from the
  config default on purpose; `.env`'s `PILLM_MODEL_PATH` overrides it. Fix env, not config.
- This Pi is CPU-only — keep `n_gpu_layers: 0`.

## Updating an existing install (model + prompt)

The usual update is a **new fine-tuned model** and/or an **updated system prompt**, both
built on the Mac. Only two files change on the Pi — copy them surgically, leaving the
hand-edited files above untouched:

- **`models/pillm-3b-q4_k_m.gguf`** — the new fine-tuned model (replaces the old one; same
  filename, so `.env`/`config.yaml` need no change).
- **`src/pillm/prompts.py`** — the system prompt (carries grading and tool-use behavior).

Steps:
```bash
cd ~/pillm
cp src/pillm/prompts.py src/pillm/prompts.py.bak      # backup, in case you edited it too
# copy the two new files from wherever the user staged them (SD card / scp), e.g.:
#   cp /media/pi/<CARD>/pillm-prompts.py src/pillm/prompts.py
#   cp /media/pi/<CARD>/pillm-3b-q4_k_m.gguf models/pillm-3b-q4_k_m.gguf
```
If you edited `prompts.py` on the Pi too, don't blindly overwrite — diff first
(`diff src/pillm/prompts.py.bak <new>`) and merge. Then restart the server (or
`sudo systemctl restart pillm` if the service is installed) and re-run Verification A,
including a grading prompt: "what does PSA 10 mean?" should be answered **directly** (no
search), and "how much is a PSA 10 Charizard?" should **search** with a sensible query.

## Setup steps

### 1. Confirm the fine-tuned model is present
```bash
ls -lh models/pillm-3b-q4_k_m.gguf
```
- If present (~1.8 GB): good, continue.
- If **missing**: it must be copied from the Mac that trained it
  (`scp user@mac:~/pillm/models/pillm-3b-q4_k_m.gguf models/`). Ask the user
  to copy it. Only if they can't, fall back to `bash scripts/download_model.sh` (stock model,
  **no fine-tune**) and set `PILLM_MODEL_PATH` to the downloaded filename.

### 2. System dependencies
```bash
sudo apt update && sudo apt install -y python3-pip build-essential cmake git
```

### 3. Python runtime deps
```bash
pip install -r requirements-pi.txt
```
This **compiles `llama-cpp-python` from source — expect 10–20 min** on a Pi 4. Be patient;
don't kill it. If it fails, read the compiler error (usually a missing `build-essential` or
`cmake` — step 2 should have covered it).

### 4. Confirm env config
A `.env` should already exist pointing at the fine-tuned model. Verify:
```bash
cat .env    # expect PILLM_MODEL_PATH=models/pillm-3b-q4_k_m.gguf
```
If it's missing, create it:
```
PILLM_MODEL_PATH=models/pillm-3b-q4_k_m.gguf
PILLM_SEARXNG_URL=http://SEARXNG-HOST:8080
PILLM_THREADS=4
HOST=0.0.0.0
PORT=8000
```
`scripts/run.sh` loads `.env` automatically.

## Verification (do all three before declaring success)

### A. Model loads and the agent works
```bash
PYTHONPATH=src PILLM_MODEL_PATH=models/pillm-3b-q4_k_m.gguf python scripts/cli.py
```
Check three behaviors:
- Direct/timeless ("what is 12 times 8?") → answers **without** searching.
- Current fact ("what is the latest version of Python?") → emits a `web_search` tool call
  and answers with a `[1]` citation.
- Grading concept ("what does PSA 10 mean?") → answers **directly** (no search); a grading
  *price* ("how much is a PSA 10 Base Set Charizard?") → **searches** with a sensible query
  (never "PSA 100").

Expect ~3–6 tok/s (slow is normal).

### B. SearXNG is reachable and returns JSON
The agent's `web_search` needs SearXNG's JSON endpoint. Check from this Pi:
```bash
curl -s "http://SEARXNG-HOST:8080/search?q=test&format=json" | head -c 200
```
- JSON back → good.
- Connection refused / HTML / 403 → **stop and tell the user**: SearXNG must be running and
  reachable on the LAN, with `formats: [html, json]` enabled in its `settings.yml`. The Pi
  cannot answer current-events questions until this works. (Direct answers still work.)

### C. Web server serves
```bash
bash scripts/run.sh        # foreground; Ctrl-C to stop
```
From another device: open `http://<this-pi-ip>:8000`. Get the Pi's IP with `hostname -I`.

## Run on boot (optional — offer it, don't assume)
**If the `pillm` service already exists** (`systemctl status pillm`), it's likely using this
Pi's hand-edited `deploy/pillm.service` — do NOT overwrite it. Just restart to pick up an
update: `sudo systemctl restart pillm`.

**Only for a fresh install**, install the unit (edit `User=`/`WorkingDirectory=` to match
this Pi — check `whoami` and `pwd`):
```bash
sudo cp deploy/pillm.service /etc/systemd/system/
sudo systemctl enable --now pillm
systemctl status pillm
journalctl -u pillm -f      # live logs
```

## Tuning knobs (`config.yaml`, only if asked)
`model.n_ctx` (lower to save RAM), `model.n_threads` (4 on a Pi 4), `agent.max_steps`,
`search.max_results`, `search.fetch_char_limit`. Env vars `PILLM_MODEL_PATH`,
`PILLM_SEARXNG_URL`, `PILLM_THREADS` override the file.

## When you're done
Report: model file confirmed, deps installed, which verification checks (A/B/C) passed, the
URL to reach the UI, and whether the systemd service was set up. Flag anything the user still
needs to do (e.g. fix SearXNG, copy the model).
