"""Thin wrapper around llama-cpp-python for streaming raw completions."""
from __future__ import annotations

from typing import Iterator, List

from llama_cpp import Llama

from .config import ModelCfg

STOP = ["<|im_end|>", "<|endoftext|>"]


class LLM:
    def __init__(self, cfg: ModelCfg):
        self.cfg = cfg
        self.llama = Llama(
            model_path=cfg.path,
            n_ctx=cfg.n_ctx,
            n_threads=cfg.n_threads,
            n_gpu_layers=cfg.n_gpu_layers,
            verbose=False,
        )

    def stream(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: List[str] | None = None,
    ) -> Iterator[str]:
        """Yield generated text chunks for a raw (already-templated) prompt."""
        for chunk in self.llama.create_completion(
            prompt,
            max_tokens=max_tokens or self.cfg.max_tokens,
            temperature=self.cfg.temperature if temperature is None else temperature,
            stop=stop or STOP,
            stream=True,
        ):
            text = chunk["choices"][0]["text"]
            if text:
                yield text
