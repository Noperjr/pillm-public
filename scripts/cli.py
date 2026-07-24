#!/usr/bin/env python
"""Quick terminal chat for testing the agent without the web server.

Usage:  PYTHONPATH=src python scripts/cli.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pillm import agent          # noqa: E402
from pillm.config import load_config  # noqa: E402
from pillm.llm import LLM        # noqa: E402


def main():
    cfg = load_config()
    print(f"Loading {cfg.model.path} …")
    llm = LLM(cfg.model)
    print(f"Ready. SearXNG: {cfg.search.searxng_url}\nType a question (Ctrl-C to quit).\n")

    history = []
    while True:
        try:
            msg = input("you › ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue

        answer = ""
        try:
            for ev in agent.run(llm, cfg, msg, history):
                if ev["type"] == "status":
                    print(f"  \033[2m{ev['text']}\033[0m")
                elif ev["type"] == "token":
                    print(ev["text"], end="", flush=True)
                    answer += ev["text"]
                elif ev["type"] == "done":
                    if ev["answer"] and not answer:
                        print(ev["answer"], end="")
                        answer = ev["answer"]
                    if ev.get("sources"):
                        print("\n\n  sources:")
                        for s in ev["sources"]:
                            print(f"    [{s['n']}] {s['url']}")
        except KeyboardInterrupt:
            # Ctrl-C during generation cancels this answer, not the session.
            print("\n  \033[2m[interrupted]\033[0m\n")
            continue
        print("\n")
        history.append({"role": "user", "content": msg})
        history.append({"role": "assistant", "content": answer})
        # Keep history bounded so long sessions don't overflow the context.
        del history[:-12]


if __name__ == "__main__":
    main()
