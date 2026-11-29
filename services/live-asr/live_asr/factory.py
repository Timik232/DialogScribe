"""Real gigaam recognizer factory; torch and gigaam are imported lazily.

The model is loaded once on the inference worker thread and shared by every
connection. Each connection gets its own ``GigaAMStreaming`` wrapper with the
same ``future_context_ms``: ``model.encoder.chunk_size`` is shared and mutable,
so contexts must never be mixed on one model.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from .core import NativeWord, Recognizer

MODEL_NAME = "v4_rnnt"
CONTEXT_MS = 320
E2E_HEAD = "e2e"


def _words(result: Any) -> list[NativeWord]:
    emitted = getattr(result, "words", None) or []
    return [NativeWord(word.text, float(word.start), float(word.end)) for word in emitted]


class GigaAMRecognizer:
    """One ``GigaAMStreaming`` wrapper per connection; all calls on the worker thread."""

    def __init__(self, wrapper: Any) -> None:
        import torch  # lazy: only after the sidecar process decided to serve

        self._torch = torch
        self._wrapper = wrapper

    def feed(self, pcm: bytes) -> list[NativeWord]:
        wave = self._torch.frombuffer(bytearray(pcm), dtype=self._torch.int16)
        wave = wave.to(self._torch.float32) / 32768
        return _words(self._wrapper.transcribe_partial(wave)[E2E_HEAD])

    def flush(self) -> list[NativeWord]:
        return _words(self._wrapper.flush()[E2E_HEAD])

    def reset(self) -> None:
        self._wrapper.reset_state()


def load_factory() -> Callable[[], Recognizer]:
    """Warm the shared model and return the per-connection factory.

    Runs on the worker thread. Environment: ``LIVE_ASR_MODEL_NAME`` (v4_rnnt),
    ``LIVE_ASR_CONTEXT_MS`` (320), ``LIVE_ASR_DEVICE`` (cpu), ``LIVE_ASR_CACHE_DIR``
    (~/.cache/gigaam, read-only mount; weights are never fetched at runtime).
    """
    cache_dir = os.environ.get("LIVE_ASR_CACHE_DIR") or os.path.expanduser("~/.cache/gigaam")
    model_name = os.environ.get("LIVE_ASR_MODEL_NAME", MODEL_NAME)
    context_ms = int(os.environ.get("LIVE_ASR_CONTEXT_MS", CONTEXT_MS))
    device = os.environ.get("LIVE_ASR_DEVICE", "cpu")
    threads = int(os.environ.get("LIVE_ASR_TORCH_THREADS", "2"))

    checkpoint = os.path.join(cache_dir, f"{model_name}.ckpt")
    if not os.path.isfile(checkpoint):
        raise RuntimeError(f"model checkpoint missing: {checkpoint}")

    import gigaam
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already fixed earlier in this process
        pass
    model = gigaam.load_model(
        model_name,
        device=device,
        fp16_encoder=False,
        download_root=cache_dir,
    )

    def create() -> Recognizer:
        wrapper = gigaam.GigaAMStreaming(
            model,
            future_context_ms=context_ms,
            word_timestamps=True,
        )
        return GigaAMRecognizer(wrapper)

    return create
