# Pillm Meshtastic bridge — Pi setup runbook (for Claude)

You are Claude Code running **on the Raspberry Pi 4**. Your job here is to set up the
**Meshtastic DM bridge**: a **Heltec V3** LoRa node is plugged into this Pi, and the bridge
makes it so that when the node receives a **direct message**, Pillm thinks and sends the
answer back to that sender over LoRa.

Read the design in `docs/meshtastic-bridge.md` first if you want the "why". This file is the
"how" — do the steps in order and run every verification before declaring success.

## The one rule that matters most

The bridge is a **separate process** (`scripts/mesh_bridge.py`) that talks to the already-
running Pillm server over HTTP (`POST /chat`). Because of that:

- **⚠️ Do NOT edit `src/pillm/server.py` or `src/pillm/agent.py`** (or `web/index.html` or
  `deploy/pillm.service`). Those are hand-edited on this Pi and are the source of truth. The
  bridge needs **none** of them changed — it only calls the HTTP API. If something about the
  bridge doesn't fit the server, fix the **bridge**, never the server.
- **Do NOT load a second copy of the model.** The whole point of the HTTP design is one model
  instance (the server's). The bridge must never import `pillm.llm` / `LLM` or call the agent
  directly — an 8 GB Pi cannot hold two model instances.
- All bridge config is **env vars (`PILLM_MESH_*`)** read from `.env`. Do **not** add a `mesh:`
  block to `config.yaml` — that would change the server's config schema.

## Prerequisites (stop if these aren't true)

1. The main Pillm server is installed and **running** on this Pi (`systemctl status pillm`
   or `bash scripts/run.sh`). The bridge is useless without it. If it isn't set up, do the
   main `pi-claude.md` runbook first.
2. The Heltec V3 is flashed with **Meshtastic firmware** (US 915 MHz band) and plugged into
   this Pi over **USB**. (Flashing is done from a browser at flasher.meshtastic.org on another
   machine — not this Pi. If it isn't flashed, tell the user; you can't do it here.)

## Setup steps

### 1. Confirm the node is detected
```bash
ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
```
Heltec V3 uses a CP2102 USB-serial chip → expect **`/dev/ttyUSB0`**. If nothing shows up, the
node isn't plugged in / not powered — stop and tell the user. If it's `ttyACM0` or `ttyUSB1`,
note it; you'll set `PILLM_MESH_DEVICE` to match in step 4.

### 2. Grant serial access
```bash
sudo usermod -aG dialout "$(whoami)"
```
This needs a **re-login** to take effect (a new shell / `sudo systemctl restart pillm-mesh`
under systemd picks it up since systemd starts fresh). If you hit a serial "permission denied"
in step 5, this is why.

### 3. Install the bridge deps
```bash
cd ~/pillm
pip install -r requirements-mesh.txt
```
Pulls in `meshtastic` (+ `pyserial`, `pypubsub`) and `requests`. This is pure-Python — fast,
no long compile (unlike `llama-cpp-python`).

### 4. Verify the server's /chat contract, THEN configure env
The bridge parses the server's SSE stream. This Pi's `server.py` is hand-edited, so **confirm
the shape** before trusting defaults. With the server running:
```bash
curl -sN -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"what is 2 plus 2?","history":[]}' | tail -5
```
- Last line looks like `data: {"type":"done","answer":"...","sources":[...]}` → **good**, the
  bridge's default parser matches.
- Different path / field names / no `done` event → the bridge falls back to concatenating
  `token` events, but if the shape is very different, **stop and report** what you saw. Fix the
  bridge parser (`ask_pillm()` in `scripts/mesh_bridge.py`), never the server.

Add any non-default settings to `.env` (only if needed — defaults suit a Heltec V3 on USB):
```
# PILLM_MESH_DEVICE=/dev/ttyUSB0        # set only if not ttyUSB0
# PILLM_MESH_ALLOWLIST=!abcd1234        # restrict who can use it; empty = anyone
# PILLM_MESH_MAX_REPLY=700
# PILLM_MESH_MAX_CHUNKS=5
# PILLM_MESH_CHUNK_DELAY=15        # seconds between chunks (10-20 is airtime-friendly)
# PILLM_MESH_COOLDOWN=30
```
Full list is documented at the top of `scripts/mesh_bridge.py` and in `docs/meshtastic-bridge.md`.

### 5. Foreground test (with the radio)
```bash
cd ~/pillm
[ -f .env ] && set -a && . ./.env && set +a
PILLM_MESH_DEVICE="${PILLM_MESH_DEVICE:-/dev/ttyUSB0}" python scripts/mesh_bridge.py
```
Expect log lines: `server health: {...}`, `this node num: <n>`, `listening for direct
messages.` Leave it running.

## Verification (do both before declaring success)

### A. A real DM round-trips
From the **Meshtastic phone app** (or another node), send a **direct message** to this Pi's
node (not a channel broadcast) — e.g. "what does PSA 10 mean?". Expected:
- An almost-immediate `thinking...` reply (the ack).
- Then, after the model runs (slow — can be a minute+), the answer arrives, possibly split
  across `(1/2)`, `(2/2)` messages.
- The bridge log shows `DM from <id>`, `answering <id>`, `sent N chunk(s)`.

If the ack arrives but no answer follows: check the server is actually answering (watch its
logs) and that SearXNG is reachable if the question needed a search. If **nothing** arrives:
serial/permission (step 2) or wrong `PILLM_MESH_DEVICE` (step 1).

### B. Broadcasts are ignored
Send a message to the node's **primary channel** (not a DM). The bridge must **not** answer it
(it only handles direct messages). If it answers channel traffic, stop — that would spam the
mesh; re-check the DM filter.

## Run on boot (offer it; don't assume)
```bash
sudo cp deploy/pillm-mesh.service /etc/systemd/system/
# edit User=/WorkingDirectory= to match this Pi (check `whoami` and `pwd`)
sudo systemctl enable --now pillm-mesh
systemctl status pillm-mesh
journalctl -u pillm-mesh -f      # live logs
```
The unit is `After=pillm.service` and reads `.env` via `EnvironmentFile=`, so it starts after
the API is up and picks up your `PILLM_MESH_*` settings.

## When you're done
Report: node device path detected, deps installed, the `/chat` contract check result, whether
the DM round-trip (A) and broadcast-ignored (B) checks passed, and whether the `pillm-mesh`
systemd service was installed. Flag anything the user must still do (flash the node, re-login
for `dialout`, fix SearXNG).
