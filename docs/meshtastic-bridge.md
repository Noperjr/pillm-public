# Meshtastic DM bridge — design plan (not built yet)

Goal: hang a Meshtastic LoRa node off the Pi. When someone sends the node a
**direct message**, Pillm thinks and replies to that same sender over LoRa.

This is a **future addition**. Nothing here is implemented. It's written so
whoever builds it (likely Claude running on the Pi) can do it without touching
the files this Pi has hand-edited.

## Guiding decision: a separate bridge process, not an edit to the server

The FastAPI server already exposes everything the bridge needs:

- `POST /chat`  → SSE stream of events, terminating in
  `{"type":"done","answer": "...","sources":[...]}`  (see `src/pillm/server.py`)
- `GET /health` → `{"ok": true, "searxng": "..."}`

So the bridge is a **standalone process that POSTs to `http://127.0.0.1:8000/chat`**
and relays the answer over the radio. Why this shape:

- **One model instance.** The server owns the ~2 GB model. If the bridge loaded
  its own `LLM`, that's two copies on an 8 GB Pi → OOM risk. Reusing the HTTP
  API keeps a single instance; llama.cpp calls stay serialized behind the
  server's existing `_LLM_LOCK`.
- **No edits to hand-edited files.** `server.py` and `agent.py` are the Pi's
  source of truth and must not be overwritten. The bridge is a *new* file plus a
  *new* systemd unit — it imports nothing from those two beyond the HTTP contract.
- **Independent failure domain.** Radio/serial problems can't take down the web UI.

New files only (nothing existing is modified):
- `scripts/mesh_bridge.py`  — the listener + worker (sketch below)
- `deploy/pillm-mesh.service` — systemd unit, `After=pillm.service`
- `requirements-mesh.txt`   — `meshtastic` (pulls in `pyserial`, `pypubsub`)
- a few new keys in `config.yaml` under a `mesh:` block (additive, safe)

## Hardware

A Meshtastic node = an ESP32/nRF52 LoRa board (Heltec V3, LILYGO T-Beam, RAK
WisBlock, etc.) flashed with Meshtastic firmware, on the right regional band
(US: 915 MHz). Connect it to the Pi by **USB** — it shows up as `/dev/ttyUSB0`
or `/dev/ttyACM0`. Add the Pi user to the serial group once:
`sudo usermod -aG dialout $USER` (re-login after). (BLE and WiFi/TCP are also
possible; USB serial is the simplest and most reliable.)

## The three hard constraints (the reason this needs a plan)

1. **LoRa payload is tiny — ~200 bytes per message.** A full cited answer will
   not fit. Two mitigations, use both:
   - Ask for a short answer: prepend a brief instruction to the query, e.g.
     `"Answer in under 600 characters, plain text, no markdown. Question: ..."`,
     or ship a dedicated short "mesh mode" system prompt.
   - **Chunk** the reply into ≤~180-byte pieces on word boundaries, prefixed
     `(1/3)`, `(2/3)`… and hard-cap the number of chunks.
2. **Everything is slow.** Model is 3–6 tok/s, plus SearXNG round-trips, plus
   LoRa airtime. A single DM answer can take **minutes**. So: send an immediate
   `"🤔 thinking…"` ack DM, process **async** on a worker thread, and put a
   timeout on the `/chat` call (~5 min) with a fallback "couldn't answer" reply.
3. **Airtime / duty cycle is shared and regulated.** Don't flood the mesh:
   rate-limit sends (a few seconds between chunks), cap chunks per answer, and
   rate-limit requests per sender.

## Message flow

1. Connect: `SerialInterface(devPath=cfg.mesh.device)` (or `TCPInterface`).
2. Subscribe to received text: `pub.subscribe(on_receive, "meshtastic.receive.text")`.
3. On receive, **filter to real DMs only**:
   - `packet["to"] == iface.myInfo.my_node_num`  (a direct message, not a
     channel broadcast — broadcasts would spam the mesh / risk bot loops)
   - it's a `TEXT_MESSAGE_APP` payload
   - `fromId` is not us, and (optional) is on an allowlist
   - sender is under its per-node rate limit
4. Send the `"🤔 thinking…"` ack DM to `fromId`.
5. Enqueue `(fromId, text)` onto a single-worker queue (model is serialized
   anyway; one at a time avoids thrash).
6. Worker POSTs to `/chat`, reads the SSE stream, keeps the final `done.answer`
   (optionally append one short source URL).
7. Post-process for LoRa: strip markdown, collapse whitespace, cap to
   `cfg.mesh.max_reply_chars`, chunk, and `sendText(chunk, destinationId=fromId,
   wantAck=True)` with a delay between chunks.
8. On timeout/error, DM a short apology.

## Config knobs (env vars — nothing in the server's `config.yaml` is touched)

The bridge reads its own settings from the environment (put them in `.env`; the
systemd unit loads it via `EnvironmentFile=`). Defaults suit a Heltec V3 on USB:

| var | default | meaning |
|-----|---------|---------|
| `PILLM_MESH_DEVICE` | `/dev/ttyUSB0` | serial device (Heltec V3 = CP2102 → ttyUSB0) |
| `PILLM_MESH_TCP_HOST` | — | if set, use TCP (node on WiFi) instead of serial |
| `PILLM_MESH_API_URL` | `http://127.0.0.1:8000` | the running pillm server |
| `PILLM_MESH_ALLOWLIST` | (empty = any) | comma-separated node ids, e.g. `!abcd1234` |
| `PILLM_MESH_MAX_REPLY` | `700` | truncate the answer to this many chars |
| `PILLM_MESH_MAX_CHUNKS` | `5` | cap LoRa messages per answer |
| `PILLM_MESH_CHUNK_BYTES` | `180` | bytes per chunk (incl. `(i/n)` tag) |
| `PILLM_MESH_CHUNK_DELAY` | `15` | seconds between chunk sends (keep 10-20 for airtime) |
| `PILLM_MESH_COOLDOWN` | `30` | per-sender cooldown seconds |
| `PILLM_MESH_TIMEOUT` | `300` | `/chat` request timeout seconds |
| `PILLM_MESH_ACK` | `thinking...` | immediate ack DM text |
| `PILLM_MESH_BRIEF` | (brief-mode preamble) | instruction prepended to the question |

## Implementation

The real bridge is **`scripts/mesh_bridge.py`** (built). The sketch below shows
the core shape; the real file adds byte-safe UTF-8 chunking, an allowlist,
per-sender cooldown, a `token`-stream fallback if `done` is absent, and a
health check on startup.

```python
# scripts/mesh_bridge.py
import json, queue, threading, time, requests
from meshtastic.serial_interface import SerialInterface
from pubsub import pub

WORK = queue.Queue()

def on_receive(packet, interface):
    d = packet.get("decoded", {})
    if d.get("portnum") != "TEXT_MESSAGE_APP":
        return
    if packet.get("to") != interface.myInfo.my_node_num:   # DMs only
        return
    frm, text = packet.get("fromId"), d.get("text", "").strip()
    if not text:
        return
    interface.sendText(ACK_TEXT, destinationId=frm)         # immediate ack
    WORK.put((frm, text))

def ask(text):
    prompt = f"Answer in under 600 characters, plain text, no markdown. Question: {text}"
    r = requests.post(f"{API_URL}/chat",
                      json={"message": prompt, "history": []},
                      stream=True, timeout=REQUEST_TIMEOUT)
    answer = ""
    for line in r.iter_lines():
        if line and line.startswith(b"data: "):
            ev = json.loads(line[6:])
            if ev.get("type") == "done":
                answer = ev.get("answer", "")
    return answer

def chunks(s, n=180):
    words, cur, out = s.split(), "", []
    for w in words:
        if len(cur) + len(w) + 1 > n:
            out.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur: out.append(cur)
    return out[:MAX_CHUNKS]

def worker(interface):
    while True:
        frm, text = WORK.get()
        try:
            ans = ask(text)[:MAX_REPLY_CHARS] or "Sorry, no answer."
            parts = chunks(ans)
            for i, p in enumerate(parts, 1):
                tag = f"({i}/{len(parts)}) " if len(parts) > 1 else ""
                interface.sendText(tag + p, destinationId=frm, wantAck=True)
                time.sleep(CHUNK_DELAY)
        except Exception as e:
            interface.sendText(f"error: {e}", destinationId=frm)

def main():
    iface = SerialInterface(devPath=DEVICE)
    pub.subscribe(on_receive, "meshtastic.receive.text")
    threading.Thread(target=worker, args=(iface,), daemon=True).start()
    while True:
        time.sleep(1)
```

## systemd unit (new file, does not touch pillm.service)

```ini
# deploy/pillm-mesh.service
[Unit]
Description=Pillm Meshtastic bridge
After=pillm.service
Requires=pillm.service

[Service]
User=pi
WorkingDirectory=/home/pi/pillm
ExecStart=/usr/bin/env python scripts/mesh_bridge.py
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

## Build/test order when the time comes

1. Flash + connect the node; confirm `/dev/ttyUSB0` and `dialout` group.
2. `pip install -r requirements-mesh.txt`.
3. **Dry run without radio:** call `ask()` + `chunks()` on a test string, print
   the chunks — validates the API contract and chunking before any RF.
4. DM the node from the Meshtastic phone app; confirm ack + chunked reply.
5. Install `pillm-mesh.service`; check `journalctl -u pillm-mesh -f`.

## Notes / open questions for later

- Mesh queries and web-UI queries share the one model via the server lock, so
  they queue behind each other. Fine for a personal node; just expect a web
  request to wait if a mesh answer is mid-flight (and vice versa).
- Consider a max-response *word* budget in a dedicated mesh system prompt rather
  than truncating mid-sentence.
- LoRa is lossy; `wantAck=True` helps but long multi-chunk answers can still
  partially drop. Keeping answers short is the best reliability lever.
- Current-events questions still need SearXNG reachable — same dependency as the
  web path.
```
