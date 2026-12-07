"""GigaAM v4 voice activity detector: inference on plain ``torch``.

The published ``vad.ckpt`` (salute-developers/GigaAM, HuggingFace revision
``de4f63d34555b07278c7e3022e2b4b7f``) is a 1.34M-parameter Conformer — 5 layers,
``d_model`` 128, 4 heads, rotary attention, x4 temporal subsampling over 40 ms
log-mel frames — with a single-logit head.  ``sigmoid(logit)`` is the probability
of speech for one 40 ms step.  The upstream ``gigaam`` package builds the model
through hydra/omegaconf and pins numpy/onnx/onnxruntime versions, which is too
heavy for the service image; this module re-implements the inference graph with
plain ``torch`` and loads the ORIGINAL ``state_dict`` unchanged
(``load_state_dict(strict=True)`` — attribute names mirror upstream exactly).

Fidelity guards:
* ``tests/test_gigaam_vad.py`` — golden probabilities for a fixed input;
* ``tools/gigaam_vad_parity.py`` — compares against the upstream
  package on real audio when it is installed.

Reference implementation (MIT): https://github.com/salute-developers/GigaAM
``gigaam/{preprocess,encoder,decoder,vad_utils}.py`` at gigaam 1.0.0.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812 - conventional torch alias

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
HOP_LENGTH = 160
N_FFT = 320
N_MELS = 64
SUBSAMPLING = 4
WINDOW_SECONDS = 10.0
BATCH_WINDOWS = 32
# Log-mel is computed per block of this many seconds: the whole-file STFT costs about
# 1.1 GB of transient memory per hour of audio (peak RSS 1545 MB at one hour, 770 MB
# with blocks; measured on CPU with four threads).
FEATURIZE_SECONDS: float = 600.0
STEP_SECONDS: float = HOP_LENGTH * SUBSAMPLING / SAMPLE_RATE  # 0.04 s
WINDOW_FRAMES: int = round(WINDOW_SECONDS * SAMPLE_RATE / (HOP_LENGTH * SUBSAMPLING)) * SUBSAMPLING

# sha256 of the upstream ``vad.ckpt`` (bytes as downloaded) and of the
# repackaged tensor-only file shipped in ``_weights`` (see README there).
UPSTREAM_CHECKPOINT_SHA256 = "b0673c0184bc30c4839e6e878d1a9d70c86fa538a29e55b24c382ddcb9afb2bf"
PACKAGED_CHECKPOINT_SHA256 = "a6e6955f64a0822091cfa9d041291755bc6cf5ad3f6e1b70d8e0c6682da60ef0"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "_weights" / "gigaam_vad_v4.pt"


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


class _Spectrogram(nn.Module):
    """Power spectrogram, torchaudio-compatible (``center=False``, reflect pad unused)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT, periodic=True))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(
            wave,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=N_FFT,
            window=self.window,
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        return spec.abs().pow(2.0)


class _MelScale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("fb", torch.zeros(N_FFT // 2 + 1, N_MELS))

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # torchaudio MelScale: (batch, freq, time) x (freq, n_mels) -> (batch, n_mels, time)
        return torch.einsum("bft,fm->bmt", spec, self.fb)


class _Featurizer(nn.Module):
    """torchaudio-compatible ``MFCC(y_type="log")`` minus the DCT: log-mel energies."""

    def __init__(self) -> None:
        super().__init__()
        self.spectrogram = _Spectrogram()
        self.mel_scale = _MelScale()

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        mel = self.mel_scale(self.spectrogram(wave))
        return torch.log(torch.clamp(mel, min=1e-9, max=1e9))


class _ConvSubsample(nn.Module):
    """Two strided convolutions: x4 temporal subsampling, 64 -> 128 channels."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(N_MELS, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # (B, n_mels, frames) -> (B, steps, d_model)
        return self.conv(features).transpose(1, 2)


class _RotaryAttention(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4, base: int = 10000) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model, d_model)
        inv_freq = 1.0 / (base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_tables(self, steps: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(steps, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)  # (steps, head_dim)
        # broadcast over (batch, steps, heads, head_dim)
        return emb.cos()[None, :, None, :], emb.sin()[None, :, None, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, steps, d_model); RoPE is applied to the input BEFORE the
        # projections (upstream ``apply_rope_before_projections=True``); values
        # come from the unrotated input.
        batch, steps, _ = x.shape
        cos, sin = self._rope_tables(steps, x.device)
        heads = self.n_heads
        dim = self.head_dim
        rotated = (
            x.reshape(batch, steps, heads, dim) * cos
            + _rotate_half(x.reshape(batch, steps, heads, dim)) * sin
        )
        rotated = rotated.reshape(batch, steps, heads * dim)

        def split(value: torch.Tensor) -> torch.Tensor:
            return value.view(batch, steps, heads, dim).transpose(1, 2)

        q, k = split(self.linear_q(rotated)), split(self.linear_k(rotated))
        v = split(self.linear_v(x))  # upstream rotates queries and keys only, never values
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(batch, steps, heads * dim)
        return self.linear_out(out)


class _ConformerConvolution(nn.Module):
    def __init__(self, d_model: int = 128, kernel_size: int = 15) -> None:
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
            bias=True,
        )
        # upstream keeps the attribute name ``batch_norm`` for the layer_norm variant
        self.batch_norm = nn.LayerNorm(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = F.glu(self.pointwise_conv1(x), dim=1)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x.transpose(1, 2)).transpose(1, 2)
        x = F.silu(x)
        x = self.pointwise_conv2(x)
        return x.transpose(1, 2)


class _ConformerFeedForward(nn.Module):
    def __init__(self, d_model: int = 128, d_ff: int = 256) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.silu(self.linear1(x)))


class _ConformerLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc_factor = 0.5
        self.norm_feed_forward1 = nn.LayerNorm(128)
        self.feed_forward1 = _ConformerFeedForward()
        self.norm_self_att = nn.LayerNorm(128)
        self.self_attn = _RotaryAttention()
        self.norm_conv = nn.LayerNorm(128)
        self.conv = _ConformerConvolution()
        self.norm_feed_forward2 = nn.LayerNorm(128)
        self.feed_forward2 = _ConformerFeedForward()
        self.norm_out = nn.LayerNorm(128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.feed_forward1(self.norm_feed_forward1(x))
        residual = residual + x * self.fc_factor

        x = self.self_attn(self.norm_self_att(residual))
        residual = residual + x

        x = self.conv(self.norm_conv(residual))
        residual = residual + x

        x = self.feed_forward2(self.norm_feed_forward2(residual))
        residual = residual + x * self.fc_factor
        return self.norm_out(residual)


class _ConformerEncoder(nn.Module):
    def __init__(self, n_layers: int = 5) -> None:
        super().__init__()
        self.pre_encode = _ConvSubsample()
        self.layers = nn.ModuleList(_ConformerLayer() for _ in range(n_layers))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: (B, n_mels, frames) -> (B, d_model, steps)
        x = self.pre_encode(features)
        for layer in self.layers:
            x = layer(x)
        return x.transpose(1, 2)


class _LogitHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.decoder_layers = nn.Sequential(nn.Conv1d(128, 1, kernel_size=1))

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.decoder_layers(encoded)[:, 0]


class _VadModel(nn.Module):
    """Attribute names mirror upstream ``GigaAMVAD`` so the checkpoint loads as is."""

    def __init__(self) -> None:
        super().__init__()
        self.preprocessor = nn.Module()
        self.preprocessor.featurizer = nn.ModuleList([_Featurizer()])
        self.encoder = _ConformerEncoder()
        self.head = _LogitHead()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_vad_state_dict(checkpoint: Path | str) -> dict[str, torch.Tensor]:
    """Load a tensor-only checkpoint (``weights_only=True``).

    Accepts either the repackaged ``gigaam_vad_v4.pt`` (flat ``state_dict`` mapping) or
    any mapping with a ``state_dict`` entry.  The upstream ``.ckpt`` itself carries an
    ``omegaconf.DictConfig`` and is NOT loadable here on purpose — repackage it with
    ``tools/gigaam_vad_pack.py``.
    """
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else None
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"GigaAM VAD checkpoint has no state_dict: {checkpoint}")
    return state_dict


def speech_timestamps(
    probs: list[float],
    step_seconds: float = STEP_SECONDS,
    duration_seconds: float | None = None,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_seconds: float = 0.25,
    min_silence_seconds: float = 0.5,
) -> list[tuple[float, float]]:
    """Speech intervals from per-step probabilities (hysteresis on the model grid).

    Port of upstream ``gigaam.vad_utils.speech_timestamps`` (MIT): a step with
    ``prob >= threshold`` starts (or continues) speech; speech ends after at least
    ``ceil(min_silence / step)`` consecutive steps below ``neg_threshold``.
    """
    if not probs:
        return []
    duration_seconds = (
        duration_seconds if duration_seconds is not None else len(probs) * step_seconds
    )
    steps_per_second = 1.0 / step_seconds
    min_silence_steps = math.ceil(min_silence_seconds / step_seconds - 1e-9)
    speeches: list[tuple[float, float]] = []
    triggered, start, temp_end = False, 0, None
    for step, prob in enumerate(probs):
        if prob >= threshold:
            temp_end = None
            if not triggered:
                triggered, start = True, step
            continue
        if prob < neg_threshold and triggered:
            if temp_end is None:
                temp_end = step
            if step - temp_end + 1 < min_silence_steps:
                continue
            if (temp_end - start) * step_seconds > min_speech_seconds:
                speeches.append((start / steps_per_second, temp_end / steps_per_second))
            temp_end, triggered = None, False
    if triggered and duration_seconds - start / steps_per_second > min_speech_seconds:
        speeches.append((start / steps_per_second, duration_seconds))
    return speeches


class GigaAMVAD:
    """Speech probability per 40 ms step + speech intervals for a 16 kHz mono signal."""

    def __init__(
        self,
        checkpoint: Path | str = DEFAULT_CHECKPOINT,
        device: str | None = None,
        batch_windows: int = BATCH_WINDOWS,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device or "cpu")
        self.batch_windows = max(1, int(batch_windows))
        self.model = _VadModel()
        self.checkpoint_sha256 = sha256_file(self.checkpoint)
        if (
            self.checkpoint.resolve() == DEFAULT_CHECKPOINT.resolve()
            and self.checkpoint_sha256 != PACKAGED_CHECKPOINT_SHA256
        ):
            raise ValueError(
                f"GigaAM VAD weights {self.checkpoint} are corrupted: sha256={self.checkpoint_sha256}, "
                f"expected {PACKAGED_CHECKPOINT_SHA256} (see _weights/README.md)"
            )
        state_dict = load_vad_state_dict(self.checkpoint)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def speech_probs(self, audio: torch.Tensor) -> torch.Tensor:
        """``audio``: 1-D float tensor at 16 kHz.  Returns a 1-D float32 CPU tensor."""
        wave = audio.detach().to(self.device, torch.float32).reshape(-1)
        if wave.numel() < N_FFT:
            return torch.empty(0, dtype=torch.float32)
        features = self._log_mel(wave)  # (1, n_mels, frames), as the whole-file featurizer
        frames = features.shape[-1]
        complete, tail_frames = divmod(frames, WINDOW_FRAMES)
        probs: list[torch.Tensor] = []
        for begin in range(0, complete, self.batch_windows):
            count = min(self.batch_windows, complete - begin) * WINDOW_FRAMES
            chunk = features[0][:, begin * WINDOW_FRAMES : begin * WINDOW_FRAMES + count]
            batch = chunk.reshape(N_MELS, -1, WINDOW_FRAMES).transpose(0, 1)
            probs.append(torch.sigmoid(self._forward(batch)).reshape(-1))
        if tail_frames:
            tail = features[:, :, complete * WINDOW_FRAMES :]
            # the tail runs as one short sequence, exactly as upstream does
            probs.append(torch.sigmoid(self._forward(tail))[0])
        return torch.cat(probs).float().cpu() if probs else torch.empty(0)

    def _log_mel(self, wave: torch.Tensor, block_samples: int | None = None) -> torch.Tensor:
        """Log-mel features ``(1, n_mels, frames)``, computed block by block.

        Blocks are cut on the hop grid and each one carries ``N_FFT - HOP_LENGTH``
        extra samples for its last frames, so the result equals the whole-file
        computation up to float32 rounding (the FFT is not bit-invariant to the batch
        length: |diff| <= 1e-6 on log-mel).  The transient buffers no longer grow with
        the recording length.
        """
        featurizer = self.model.preprocessor.featurizer[0]
        block = int(block_samples or FEATURIZE_SECONDS * SAMPLE_RATE)
        total = wave.numel()
        if total <= block + N_FFT - HOP_LENGTH:
            return featurizer(wave[None])
        parts: list[torch.Tensor] = []
        for start in range(0, total, block):
            chunk = wave[start : start + block + N_FFT - HOP_LENGTH]
            if chunk.numel() < N_FFT:  # a tail shorter than one window has no frames
                break
            parts.append(featurizer(chunk[None]))
        return torch.cat(parts, dim=-1)

    def _forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.model.head(self.model.encoder(features))

    def speech_segments(
        self,
        audio: torch.Tensor,
        threshold: float = 0.5,
        neg_threshold: float = 0.35,
        min_speech_seconds: float = 0.25,
        min_silence_seconds: float = 0.5,
        pad_seconds: float = 0.2,
        max_segment_seconds: float | None = 15.0,
        merge_gap_seconds: float = 0.0,
    ) -> list[tuple[float, float]]:
        """Speech intervals in seconds on the 40 ms grid, padded and length-capped."""
        probs = self.speech_probs(audio).tolist()
        duration = audio.numel() / SAMPLE_RATE
        segments = speech_timestamps(
            probs,
            duration_seconds=duration,
            threshold=threshold,
            neg_threshold=neg_threshold,
            min_speech_seconds=min_speech_seconds,
            min_silence_seconds=min_silence_seconds,
        )
        return postprocess_segments(
            segments,
            duration=duration,
            pad_seconds=pad_seconds,
            max_segment_seconds=max_segment_seconds,
            merge_gap_seconds=merge_gap_seconds,
        )


def postprocess_segments(
    segments: list[tuple[float, float]],
    duration: float,
    pad_seconds: float = 0.2,
    max_segment_seconds: float | None = 15.0,
    merge_gap_seconds: float = 0.0,
) -> list[tuple[float, float]]:
    """Pad, merge close neighbours and cap the length of speech intervals."""
    padded = [
        (max(0.0, start - pad_seconds), min(duration, end + pad_seconds)) for start, end in segments
    ]
    merged: list[tuple[float, float]] = []
    for start, end in padded:
        if merged and start - merged[-1][1] <= merge_gap_seconds:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    if not max_segment_seconds or max_segment_seconds <= 0:
        return merged
    capped: list[tuple[float, float]] = []
    for start, end in merged:
        cursor = start
        while duration > start and end - cursor > max_segment_seconds:
            capped.append((cursor, cursor + max_segment_seconds))
            cursor += max_segment_seconds
        capped.append((cursor, end))
    return capped


_VAD_CACHE: dict[tuple[str, str], GigaAMVAD] = {}
_VAD_CACHE_LOCK = threading.Lock()


def get_vad(checkpoint: Path | str | None = None, device: str | None = None) -> GigaAMVAD:
    """Process-wide cached VAD; the model is stateless in eval mode (safe under threads).

    ``checkpoint`` defaults to ``$GIGAAM_VAD_CHECKPOINT`` when set, else to the packaged
    weights.
    """
    checkpoint = checkpoint or os.environ.get("GIGAAM_VAD_CHECKPOINT") or DEFAULT_CHECKPOINT
    key = (str(Path(checkpoint).resolve()), str(device or "cpu"))
    with _VAD_CACHE_LOCK:
        vad = _VAD_CACHE.get(key)
        if vad is None:
            vad = GigaAMVAD(checkpoint=key[0], device=key[1])
            _VAD_CACHE[key] = vad
            logger.info("GigaAM VAD loaded: %s (device=%s)", key[0], key[1])
        return vad


def release_vad_cache() -> list[str]:
    """Drop cached VAD instances (used by :func:`diarization.release_diarization_models`)."""
    with _VAD_CACHE_LOCK:
        released = [f"gigaam_vad:{path}@{device}" for path, device in _VAD_CACHE]
        _VAD_CACHE.clear()
        return released
