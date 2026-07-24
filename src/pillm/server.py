"""FastAPI server: serves the chat UI and streams agent events over SSE."""
from __future__ import annotations

import json
import queue
import threading
from functools import partial
from pathlib import Path
from typing import List

import anyio.to_thread
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from . import agent
from .config import load_config
from .llm import LLM

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

app = FastAPI(title="Pillm")

# llama.cpp is not safe to call concurrently; serialize generations.
_LLM_LOCK = threading.Lock()
_SENTINEL = object()


class _State:
    cfg = None
    llm = None


state = _State()


@app.on_event("startup")
def _startup() -> None:
    state.cfg = load_config()
    print(f"[pillm] loading model: {state.cfg.model.path}")
    state.llm = LLM(state.cfg.model)
    print(f"[pillm] ready. searxng: {state.cfg.search.searxng_url}")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"ok": state.llm is not None, "searxng": state.cfg.search.searxng_url}


@app.post("/chat")
async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
    history = [m.model_dump() for m in req.history]
    q: "queue.Queue[object]" = queue.Queue()
    cancel_event = threading.Event()

    def worker() -> None:
        # Runs in a plain thread (not FastAPI's threadpool) so it can outlive
        # a single next()/threadpool dispatch and be told to stop via
        # cancel_event, since a blocking llama.cpp call can't be interrupted.
        with _LLM_LOCK:
            try:
                for event in agent.run(
                    state.llm, state.cfg, req.message, history,
                    should_stop=cancel_event.is_set,
                ):
                    if cancel_event.is_set():
                        return
                    q.put(event)
            except Exception as e:  # noqa: BLE001
                q.put({"type": "status", "text": f"error: {e}"})
                q.put({"type": "done", "answer": "", "sources": []})
            finally:
                q.put(_SENTINEL)

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        try:
            while True:
                # Client gone (dropped tab, locked phone screen)? Stop pulling
                # more work instead of draining a full generation nobody reads.
                if await request.is_disconnected():
                    break
                try:
                    item = await anyio.to_thread.run_sync(partial(q.get, timeout=1.0))
                except queue.Empty:
                    continue
                if item is _SENTINEL:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            # Tell the worker to stop at its next check, whatever caused us
            # to stop reading (disconnect, client caught up, or an error).
            cancel_event.set()

    return StreamingResponse(gen(), media_type="text/event-stream")


def main() -> None:
    import uvicorn

    cfg = load_config()
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port)


if __name__ == "__main__":
    main()
