"""The tool-use agent loop.

`run()` is a generator that yields UI events as it works:
    {"type": "token",  "text": ...}      # a chunk of the streaming answer
    {"type": "status", "text": ...}      # "searching…", "reading…", errors
    {"type": "source", "source": {...}}  # a numbered citation source
    {"type": "done",   "answer": ..., "sources": [...]}
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Callable, Iterator, List

from .config import Config
from .prompts import SYSTEM_PROMPT, build_prompt
from .tools import fetch_url, web_search

if TYPE_CHECKING:  # avoid importing llama_cpp unless we actually run the model
    from .llm import LLM

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"


def _balanced_json(s: str) -> str | None:
    """Return the first balanced {...} object found in s, or None."""
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        c = s[i]
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def parse_tool_calls(text: str) -> List[dict]:
    """Extract every {name, arguments} object from <tool_call> blocks. Tolerant
    of unterminated tags (the stop token can cut the closing tag)."""
    calls: List[dict] = []
    idx = 0
    while True:
        i = text.find(TOOL_OPEN, idx)
        if i < 0:
            break
        js = _balanced_json(text[i + len(TOOL_OPEN) :])
        if js:
            try:
                calls.append(json.loads(js))
            except json.JSONDecodeError:
                pass
        close = text.find(TOOL_CLOSE, i)
        idx = close + len(TOOL_CLOSE) if close >= 0 else len(text)
    return calls


def _safe_emit_len(buf: str) -> int:
    """How many chars of an answer buffer are safe to stream to the UI without
    accidentally leaking the start of a <tool_call> tag."""
    i = buf.find(TOOL_OPEN)
    if i != -1:
        return i
    lt = buf.rfind("<")
    if lt != -1 and TOOL_OPEN.startswith(buf[lt:]):
        return lt  # trailing fragment might grow into <tool_call>
    return len(buf)


def run(
    llm: "LLM",
    cfg: Config,
    message: str,
    history: List[dict] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Iterator[dict]:
    messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": message})

    sources: List[dict] = []

    for _ in range(cfg.agent.max_steps):
        if should_stop is not None and should_stop():
            return

        prompt = build_prompt(messages)

        buf = ""
        decided: str | None = None   # None | "answer" | "tool"
        emitted = 0

        for tok in llm.stream(prompt, stop=["<|im_end|>", "<|endoftext|>"]):
            if should_stop is not None and should_stop():
                return
            buf += tok
            if decided is None:
                s = buf.lstrip()
                if not s:
                    continue
                if s.startswith(TOOL_OPEN):
                    decided = "tool"
                elif TOOL_OPEN.startswith(s):
                    continue  # still ambiguous, keep buffering
                else:
                    decided = "answer"
            if decided == "answer":
                safe = _safe_emit_len(buf)
                if safe > emitted:
                    yield {"type": "token", "text": buf[emitted:safe]}
                    emitted = safe

        if decided == "answer":
            safe = _safe_emit_len(buf)
            if safe > emitted:
                yield {"type": "token", "text": buf[emitted:safe]}

        full = buf.strip()

        if TOOL_OPEN in full:
            messages.append({"role": "assistant", "content": full})
            calls = parse_tool_calls(full)
            if not calls:
                messages.append(
                    {"role": "user", "content": "<tool_response>\nError: could not "
                     "parse your tool call. Reply with valid JSON or answer "
                     "directly.\n</tool_response>"}
                )
                continue

            for call in calls:
                name = call.get("name")
                args = call.get("arguments") or {}

                if name == "web_search":
                    query = str(args.get("query", "")).strip()
                    yield {"type": "status", "text": f"🔍 Searching: {query}"}
                    try:
                        results = web_search(cfg.search, query)
                    except Exception as e:  # noqa: BLE001
                        yield {"type": "status", "text": f"⚠️ Search failed: {e}"}
                        messages.append(
                            {"role": "user", "content":
                             f"<tool_response>\nSearch error: {e}\n</tool_response>"}
                        )
                        continue

                    blocks = []
                    for r in results:
                        n = len(sources) + 1
                        src = {"n": n, "title": r["title"], "url": r["url"]}
                        sources.append(src)
                        yield {"type": "source", "source": src}
                        blocks.append(
                            f'[{n}] {r["title"]}\n{r["url"]}\n{r["content"]}'
                        )
                    body = "\n\n".join(blocks) if blocks else "No results found."
                    messages.append(
                        {"role": "user",
                         "content": f"<tool_response>\n{body}\n</tool_response>"}
                    )

                elif name == "fetch_url":
                    url = str(args.get("url", "")).strip()
                    yield {"type": "status", "text": f"📄 Reading: {url}"}
                    try:
                        text = fetch_url(cfg.search, url)
                    except Exception as e:  # noqa: BLE001
                        text = f"Error fetching page: {e}"
                        yield {"type": "status", "text": f"⚠️ Fetch failed: {e}"}
                    messages.append(
                        {"role": "user", "content":
                         f"<tool_response>\nContent of {url}:\n{text}\n</tool_response>"}
                    )

                else:
                    messages.append(
                        {"role": "user", "content":
                         f"<tool_response>\nUnknown tool: {name}\n</tool_response>"}
                    )
            continue

        # No tool call -> this is the final answer.
        messages.append({"role": "assistant", "content": full})
        yield {"type": "done", "answer": full, "sources": sources}
        return

    yield {
        "type": "done",
        "answer": "I reached my tool-use limit before finishing. Here is what I "
                  "gathered — try asking a narrower question.",
        "sources": sources,
    }
