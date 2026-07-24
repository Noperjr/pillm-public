"""Configuration loading: config.yaml + environment overrides."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ModelCfg:
    path: str = "models/qwen2.5-3b-instruct-q4_k_m.gguf"
    n_ctx: int = 8192
    n_threads: int = 4            # Pi 4 has 4 cores
    n_gpu_layers: int = 0         # CPU-only on the Pi
    temperature: float = 0.3
    max_tokens: int = 1024


@dataclass
class AgentCfg:
    max_steps: int = 6            # tool calls before we force a final answer


@dataclass
class SearchCfg:
    searxng_url: str = "http://localhost:8080"
    max_results: int = 5
    fetch_char_limit: int = 6000  # truncate fetched pages to keep context small
    timeout: int = 20


@dataclass
class ServerCfg:
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass
class Config:
    model: ModelCfg = field(default_factory=ModelCfg)
    agent: AgentCfg = field(default_factory=AgentCfg)
    search: SearchCfg = field(default_factory=SearchCfg)
    server: ServerCfg = field(default_factory=ServerCfg)


def _make(cls, data: dict | None, section: str):
    """Build a section dataclass, warning about (instead of crashing on)
    unknown keys — a typo in config.yaml shouldn't take the server down."""
    data = data or {}
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        print(
            f"[config] ignoring unknown key(s) in '{section}': {', '.join(unknown)}",
            file=sys.stderr,
        )
    return cls(**{k: v for k, v in data.items() if k in known})


def _env_int(name: str, current: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return current
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{name} must be an integer, got {raw!r}")


def load_config(path: str = "config.yaml") -> Config:
    # Look in the CWD first (the documented contract — run.sh/systemd cd to the
    # repo root); fall back to the repo root so e.g. scripts/cli.py also works
    # when launched from elsewhere.
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        candidate = Path(__file__).resolve().parents[2] / path
        if candidate.exists():
            p = candidate

    data: dict = {}
    if p.exists():
        with open(p) as f:
            data = yaml.safe_load(f) or {}

    cfg = Config(
        model=_make(ModelCfg, data.get("model"), "model"),
        agent=_make(AgentCfg, data.get("agent"), "agent"),
        search=_make(SearchCfg, data.get("search"), "search"),
        server=_make(ServerCfg, data.get("server"), "server"),
    )

    # Environment overrides win over the file (handy for the Pi / systemd).
    if os.environ.get("PILLM_MODEL_PATH"):
        cfg.model.path = os.environ["PILLM_MODEL_PATH"]
    if os.environ.get("PILLM_SEARXNG_URL"):
        cfg.search.searxng_url = os.environ["PILLM_SEARXNG_URL"]
    cfg.search.searxng_url = cfg.search.searxng_url.rstrip("/")
    cfg.model.n_threads = _env_int("PILLM_THREADS", cfg.model.n_threads)
    # .env sets HOST/PORT for run.sh; honour them here too so every entry point
    # (uvicorn via run.sh, `python -m pillm.server`, etc.) agrees.
    if os.environ.get("HOST"):
        cfg.server.host = os.environ["HOST"]
    cfg.server.port = _env_int("PORT", cfg.server.port)

    return cfg
