#!/usr/bin/env python3
"""Meshtastic <-> Pillm bridge.

Listens on a Heltec V3 (or any Meshtastic node) attached to this Pi. When the
node receives a DIRECT message, we ask the local pillm server for an answer and
send it back to the sender over LoRa, chunked to fit the ~200-byte radio limit.

Design notes (see docs/meshtastic-bridge.md):
  * This is a SEPARATE process. It talks to the running server over HTTP
    (POST /chat), so there is only ONE model instance and we never touch the
    Pi's hand-edited server.py / agent.py.
  * Answers are kept short (a brief-mode instruction) and chunked. LoRa is slow
    and airtime is shared, so we rate-limit and cap chunk count.

All config is via env vars (defaults are sane for a Heltec V3 over USB):

  PILLM_MESH_DEVICE        serial device (default /dev/ttyUSB0)
  PILLM_MESH_TCP_HOST      if set, use TCP instead of serial (node on WiFi)
  PILLM_MESH_API_URL       pillm server (default http://127.0.0.1:8000)
  PILLM_MESH_ALLOWLIST     comma-separated node ids (e.g. !abcd1234); empty=any
  PILLM_MESH_MAX_REPLY     max answer chars before truncation (default 700)
  PILLM_MESH_MAX_CHUNKS    max LoRa messages per answer (default 5)
  PILLM_MESH_CHUNK_BYTES   bytes per chunk incl. tag (default 180)
  PILLM_MESH_CHUNK_DELAY   seconds between chunk sends (default 15)
  PILLM_MESH_COOLDOWN      per-sender cooldown seconds (default 30)
  PILLM_MESH_TIMEOUT       /chat request timeout seconds (default 300)
  PILLM_MESH_ACK           ack text sent immediately (default "thinking...")
  PILLM_MESH_BRIEF         brief-mode instruction prepended to the question
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time

import requests

try:
    from pubsub import pub
except ImportError:  # pragma: no cover
    sys.exit("Missing deps. Run: pip install -r requirements-mesh.txt")

BROADCAST_ADDR = 0xFFFFFFFF


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


DEVICE = _env("PILLM_MESH_DEVICE", "/dev/ttyUSB0")
TCP_HOST = os.environ.get("PILLM_MESH_TCP_HOST")  # optional
API_URL = _env("PILLM_MESH_API_URL", "http://127.0.0.1:8000").rstrip("/")
ALLOWLIST = {s.strip() for s in _env("PILLM_MESH_ALLOWLIST", "").split(",") if s.strip()}
MAX_REPLY = int(_env("PILLM_MESH_MAX_REPLY", "700"))
MAX_CHUNKS = int(_env("PILLM_MESH_MAX_CHUNKS", "5"))
CHUNK_BYTES = int(_env("PILLM_MESH_CHUNK_BYTES", "180"))
# Seconds to wait between sending each LoRa chunk. LoRa airtime is shared and
# duty-cycle limited, so keep this generous (10-20s) to avoid flooding the mesh.
CHUNK_DELAY = float(_env("PILLM_MESH_CHUNK_DELAY", "15"))
COOLDOWN = float(_env("PILLM_MESH_COOLDOWN", "30"))
TIMEOUT = float(_env("PILLM_MESH_TIMEOUT", "300"))
ACK_TEXT = _env("PILLM_MESH_ACK", "thinking...")
BRIEF = _env(
    "PILLM_MESH_BRIEF",
    "Answer in under 600 characters, plain text, no markdown. Question: ",
)

# sender id is "!hex" when fromId is present, or the numeric node id otherwise
WORK: "queue.Queue[tuple[str | int, str]]" = queue.Queue()
_last_seen: dict[str | int, float] = {}  # sender -> last accepted timestamp


def log(*a) -> None:
    print("[mesh]", *a, flush=True)


# --------------------------------------------------------------------------- #
# Answer post-processing
# --------------------------------------------------------------------------- #
def strip_markdown(s: str) -> str:
    """Cheap plain-texting for radio: drop the markup that wastes bytes."""
    import re

    s = re.sub(r"```.*?```", " ", s, flags=re.DOTALL)  # code fences
    s = re.sub(r"[*_`#>]+", "", s)                      # emphasis/heading marks
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)      # [text](url) -> text
    s = re.sub(r"\s+", " ", s)                          # collapse whitespace
    return s.strip()


def chunk(text: str, budget: int) -> list[str]:
    """Split into pieces whose UTF-8 length is <= budget, on word boundaries.
    A single over-long word is hard-split by bytes. Returns ALL pieces; the
    caller applies the chunk cap (and marks truncation)."""
    words = text.split()
    out: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand.encode("utf-8")) <= budget:
            cur = cand
            continue
        if cur:
            out.append(cur)
            cur = ""
        # word alone may still exceed budget -> hard byte-split it
        wb = w.encode("utf-8")
        while len(wb) > budget:
            piece = wb[:budget]
            # don't split a multibyte char: drop trailing continuation bytes,
            # and a dangling lead byte, so the whole char moves to the next piece
            while piece and (piece[-1] & 0xC0) == 0x80:
                piece = piece[:-1]
            if piece and (piece[-1] & 0xC0) == 0xC0:
                piece = piece[:-1]
            if not piece:  # budget smaller than one char — emit the raw cut
                piece = wb[:budget]
            out.append(piece.decode("utf-8", "ignore"))
            wb = wb[len(piece):]
        cur = wb.decode("utf-8", "ignore")
    if cur:
        out.append(cur)
    return out


def ask_pillm(question: str) -> str:
    """POST to the local server's /chat SSE endpoint and return the answer.

    Tolerant of the exact event shape: prefers the final `done.answer`, but
    falls back to concatenating streamed `token` events if `done` is absent."""
    prompt = BRIEF + question
    tokens: list[str] = []
    answer = ""
    with requests.post(
        f"{API_URL}/chat",
        json={"message": prompt, "history": []},
        stream=True,
        timeout=TIMEOUT,
    ) as r:
        r.raise_for_status()
        # SSE responses often lack a charset header; requests then decodes as
        # ISO-8859-1 and mangles any non-ASCII answer. Force UTF-8.
        r.encoding = "utf-8"
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data: "):
                continue
            try:
                ev = json.loads(raw[6:])
            except json.JSONDecodeError:
                continue
            t = ev.get("type")
            if t == "token":
                tokens.append(ev.get("text", ""))
            elif t == "done":
                answer = ev.get("answer", "") or "".join(tokens)
    return (answer or "".join(tokens)).strip()


# --------------------------------------------------------------------------- #
# Radio I/O
# --------------------------------------------------------------------------- #
def send_dm(iface, dest: str, text: str) -> None:
    iface.sendText(text, destinationId=dest, wantAck=True)


def worker(iface) -> None:
    while True:
        frm, text = WORK.get()
        log(f"answering {frm}: {text!r}")
        try:
            raw = ask_pillm(text)
            clean = strip_markdown(raw)[:MAX_REPLY] or "Sorry, I couldn't answer that."
            budget = CHUNK_BYTES - 8  # leave room for the "(9/9) " tag
            parts = chunk(clean, budget)
            if len(parts) > MAX_CHUNKS:  # cap, but don't truncate silently
                log(f"answer needs {len(parts)} chunks, capping at {MAX_CHUNKS}")
                parts = parts[:MAX_CHUNKS]
                p = parts[-1]
                while p and len((p + "...").encode("utf-8")) > budget:
                    p = p[:-1]
                parts[-1] = p + "..."
            n = len(parts)
            for i, p in enumerate(parts, 1):
                tag = f"({i}/{n}) " if n > 1 else ""
                send_dm(iface, frm, tag + p)
                if i < n:
                    time.sleep(CHUNK_DELAY)
            log(f"sent {n} chunk(s) to {frm}")
        except requests.Timeout:
            send_dm(iface, frm, "Timed out thinking. Try a shorter question.")
        except Exception as e:  # noqa: BLE001
            log(f"error answering {frm}: {e}")
            try:
                send_dm(iface, frm, f"error: {e}")
            except Exception:  # noqa: BLE001
                pass
        finally:
            WORK.task_done()


def make_on_receive(iface, my_num: int):
    def on_receive(packet=None, interface=None) -> None:
        try:
            if not packet:
                return
            dec = packet.get("decoded") or {}
            if dec.get("portnum") != "TEXT_MESSAGE_APP":
                return
            if packet.get("to") != my_num:  # DMs addressed to us only
                return
            # sendText wants "!hex" or a numeric node id — never a decimal string
            frm = packet.get("fromId") or packet.get("from")
            if frm is None or packet.get("from") == my_num:  # ignore ourselves
                return
            if ALLOWLIST and frm not in ALLOWLIST:
                log(f"ignoring {frm} (not in allowlist)")
                return
            text = (dec.get("text") or "").strip()
            if not text:
                return
            now = time.monotonic()
            last = _last_seen.get(frm, 0.0)
            if now - last < COOLDOWN:
                log(f"cooldown active for {frm}, dropping")
                return
            _last_seen[frm] = now

            log(f"DM from {frm}: {text!r}")
            try:
                send_dm(iface, frm, ACK_TEXT)
            except Exception as e:  # noqa: BLE001
                log(f"ack send failed: {e}")
            WORK.put((frm, text))
        except Exception as e:  # noqa: BLE001
            log(f"on_receive error: {e}")

    return on_receive


def connect_interface():
    if TCP_HOST:
        from meshtastic.tcp_interface import TCPInterface

        log(f"connecting via TCP to {TCP_HOST}")
        return TCPInterface(hostname=TCP_HOST)
    from meshtastic.serial_interface import SerialInterface

    log(f"connecting via serial {DEVICE}")
    return SerialInterface(devPath=DEVICE)


def my_node_num(iface) -> int:
    info = getattr(iface, "myInfo", None)
    if info is not None and getattr(info, "my_node_num", None) is not None:
        return info.my_node_num
    # fallback for older/newer lib versions
    node = iface.getMyNodeInfo()
    return node["num"]


def main() -> None:
    # sanity: is the server up?
    try:
        h = requests.get(f"{API_URL}/health", timeout=5).json()
        log(f"server health: {h}")
    except Exception as e:  # noqa: BLE001
        log(f"WARNING: could not reach {API_URL}/health: {e}")

    iface = connect_interface()
    my_num = my_node_num(iface)
    log(f"this node num: {my_num}")

    threading.Thread(target=worker, args=(iface,), daemon=True).start()
    # pypubsub holds listeners by WEAK reference — an anonymous closure would be
    # garbage-collected and the subscription would silently die. Keep `handler`
    # alive for the life of main().
    handler = make_on_receive(iface, my_num)
    pub.subscribe(handler, "meshtastic.receive.text")
    log("listening for direct messages. Ctrl-C to stop.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log("shutting down")
    finally:
        try:
            iface.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
