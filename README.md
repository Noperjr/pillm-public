# Pillm

A tiny, local, **web-searching LLM assistant** built to run on a Raspberry Pi 4 (8 GB).
It runs a small quantized model with `llama.cpp`, wraps it in a tool-use agent that
can **search the web** (via your SearXNG box) and **fetch/read pages**, and serves a
streaming chat UI on your LAN.

```
Pi 4 ──►  Qwen2.5-3B (GGUF, llama.cpp)
            │  emits <tool_call>
            ▼
        agent loop ──► web_search ──► SearXNG (your other machine)
            │      └──► fetch_url  ──► trafilatura (readable text)
            ▼
        streaming answer + [1][2] citations ──► web UI (browser on LAN)
```

## Key idea

The model is **not trained to know the web** — it's trained/prompted to *use tools*.
Fresh facts come from SearXNG at query time. Fine-tuning (optional) only makes the
model emit the `<tool_call>` format more reliably.

---

## Quick start (no training) — get it working first

Do this on the Mac to validate, then repeat on the Pi.

```bash
# 1. Install runtime deps
pip install -r requirements-pi.txt

# 2. Download a ready-to-run quantized model (~2 GB)
bash scripts/download_model.sh

# 3. Point at your SearXNG box (already set in config.yaml; env wins)
export PILLM_SEARXNG_URL=http://SEARXNG-HOST:8080

# 4a. Try it in the terminal
PYTHONPATH=src python scripts/cli.py

# 4b. …or run the web UI and open http://<host>:8000
bash scripts/run.sh
```

> **SearXNG must expose JSON.** In its `settings.yml`:
> ```yaml
> search:
>   formats: [html, json]
> ```

---

## Running on the Raspberry Pi

1. Fresh Pi OS (64-bit). Install build tools + Python:
   ```bash
   sudo apt update && sudo apt install -y python3-pip build-essential cmake git
   ```
2. Copy this repo over, then:
   ```bash
   pip install -r requirements-pi.txt        # compiles llama-cpp-python (takes a while)
   # copy the fine-tuned models/pillm-3b-q4_k_m.gguf from the Mac (preferred),
   # or fall back to the stock model: bash scripts/download_model.sh
   export PILLM_SEARXNG_URL=http://SEARXNG-HOST:8080
   bash scripts/run.sh
   ```
3. Open `http://<pi-ip>:8000` from any device on the network.

**Performance:** the 3B model runs ~3–6 tok/s on a Pi 4. If that's too slow, grab the
1.5B model (see `scripts/download_model.sh`) and set `PILLM_MODEL_PATH` to it.

**Run as a service:** install `deploy/pillm.service` (edit `User=`/`WorkingDirectory=`
first): `sudo cp deploy/pillm.service /etc/systemd/system/ && sudo systemctl enable --now pillm`.

**Detailed Pi runbook:** see `pi-claude.md` (install vs. update, verification checks).

---

## Optional: fine-tune the model (on the Mac)

Fine-tuning uses **MLX LoRA** (the right tool for Apple Silicon) to make the model
emit clean tool calls and cite sources. Then we merge + convert to GGUF for the Pi.

```bash
pip install -r requirements-train.txt

bash train/lora_train.sh   # 1. build dataset + LoRA fine-tune  -> train/adapters/
bash train/fuse.sh         # 2. merge adapters into a full model -> train/fused/
bash train/to_gguf.sh      # 3. convert + quantize               -> models/pillm-3b-q4_k_m.gguf
```

Then deploy `models/pillm-3b-q4_k_m.gguf` to the Pi and set
`PILLM_MODEL_PATH=models/pillm-3b-q4_k_m.gguf`.

**Improve the fine-tune:** the dataset in `train/make_dataset.py` currently has
~166 examples across 7 categories (search / search+fetch / answer-directly /
query-refine / stay-honest / card-grading-concepts / card-grading-prices) — add
entries to any `*_CASES` list to grow it. The system prompt is imported from
`src/pillm/prompts.py`, so training always matches inference. When picking a
checkpoint, evaluate **behavior** (does it search when it should, and only
then?), not just val loss — see the note in `train/lora_train.sh`.

---

## Layout

```
config.yaml              model/agent/search settings (env vars override)
src/pillm/
  config.py              config loading
  prompts.py             system prompt, tool schema, ChatML builder
  llm.py                 llama.cpp streaming wrapper
  tools.py               web_search (SearXNG) + fetch_url (trafilatura)
  agent.py               the tool-use loop (streams events)
  server.py              FastAPI + SSE
web/index.html           streaming chat UI
scripts/                 download_model.sh, run.sh, cli.py, mesh_bridge.py
deploy/                  pillm.service, pillm-mesh.service (systemd units)
docs/                    Meshtastic DM bridge design + Pi setup runbook
train/                   make_dataset.py, lora_train.sh, fuse.sh, to_gguf.sh
```

**Meshtastic DM bridge (optional):** hook a LoRa node (e.g. Heltec V3) to the Pi
and DM it questions; answers come back chunked over the mesh. See
`docs/meshtastic-bridge.md` (design) and `docs/mesh-setup.CLAUDE.md` (setup).

## Tuning knobs (`config.yaml`)

| Setting | What it does |
|---|---|
| `model.path` | which GGUF to load |
| `model.n_threads` | CPU threads (4 on a Pi 4) |
| `model.n_ctx` | context window; lower it to save RAM |
| `agent.max_steps` | max tool calls before forcing an answer |
| `search.searxng_url` | your SearXNG instance |
| `search.max_results` | results per search |
| `search.fetch_char_limit` | truncate fetched pages (keeps context small) |

---

## License

The **code** in this repository is licensed under the **GNU General Public License
v3.0** — see [`LICENSE`](LICENSE).

Note on the **model**: the fine-tuned weights (`models/pillm-3b-q4_k_m.gguf`, not included
in this repo) are a derivative of
[Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and are governed
by the **Qwen Research License Agreement (non-commercial use only)**. The GPL-3.0 license
above covers this repository's source code, not the model weights.
